"""Fixed Oracle 21c queries for the inspected IFERARO minute-data schema.

The raw Greeks primary key is (SYMBOL, DATETIME, EXP_DATE, STRIKE, RIGHT).
Queries receive one JSON array through the ``requests`` CLOB bind. Request
timestamps use ISO dates with six fractional-second digits. No catalog reads,
source guessing, user-defined functions, or per-trade SQL executions are needed.

GEX guards Greek point lookups because underestimated JSON cardinality can
otherwise trigger large full scans. Oracle chooses OI joins and parallelism;
ordered strike ranges stop after the requested number of distinct strikes.
"""

GEX_SQL = """
WITH request_times AS (
    SELECT j.symbol,
           j.expiration,
           j.strikes,
           j.start_at,
           j.end_at - j.start_at AS duration
    FROM JSON_TABLE(:requests, '$[*]' COLUMNS (
        symbol VARCHAR2(10) PATH '$.symbol' ERROR ON ERROR,
        expiration DATE PATH '$.expiration' ERROR ON ERROR,
        strikes NUMBER PATH '$.strikes' ERROR ON ERROR,
        start_at TIMESTAMP PATH '$.start' ERROR ON ERROR,
        end_at TIMESTAMP PATH '$.end' ERROR ON ERROR
    )) j
), requests AS (
    SELECT r.*,
           GREATEST(1, CEIL(EXTRACT(DAY FROM r.duration) * 1440
                         + EXTRACT(HOUR FROM r.duration) * 60
                         + EXTRACT(MINUTE FROM r.duration)
                         + EXTRACT(SECOND FROM r.duration) / 60)) AS minute_count
    FROM request_times r
), minute_offsets AS (
    SELECT LEVEL - 1 AS minute_offset
    FROM dual
    CONNECT BY LEVEL <= 1440
), requested_minutes AS (
    SELECT r.symbol AS underlying,
           s.symbol AS option_symbol,
           r.expiration,
           r.strikes,
           TRUNC(CAST(r.start_at AS DATE)) AS oi_date,
           r.start_at + NUMTODSINTERVAL(n.minute_offset, 'MINUTE') AS stamp
    FROM requests r
    JOIN OPT_SYMBOL s ON s.underlying_symbol = r.symbol
    JOIN minute_offsets n ON n.minute_offset < r.minute_count
), minute_spots AS (
    SELECT r.*,
           (SELECT /*+ NO_UNNEST INDEX(g TDO_GREEKS_ALL_1M_RAW_PK) */ g.underlying_price
            FROM TDO_GREEKS_ALL_1M_RAW g
            WHERE g.symbol = r.option_symbol
              AND g.datetime = r.stamp
              AND g.underlying_price > 0
              AND ROWNUM = 1) AS spot
    FROM requested_minutes r
)
SELECT /*+ LEADING(r) USE_NL(gc gp)
           INDEX(gc TDO_GREEKS_ALL_1M_RAW_PK)
           INDEX(gp TDO_GREEKS_ALL_1M_RAW_PK) */
       r.underlying AS symbol,
       r.stamp AS datetime,
       c.strike,
       CASE WHEN NVL(oc.open_interest, 0) = 0 THEN 0
            WHEN oc.open_interest < 0 OR gc.gamma IS NULL OR gc.gamma < 0
                 OR gc.underlying_price IS NULL OR gc.underlying_price <= 0
            THEN NULL
            ELSE oc.open_interest * gc.gamma * POWER(gc.underlying_price, 2)
       END AS call_gex,
       CASE WHEN NVL(op.open_interest, 0) = 0 THEN 0
            WHEN op.open_interest < 0 OR gp.gamma IS NULL OR gp.gamma < 0
                 OR gp.underlying_price IS NULL OR gp.underlying_price <= 0
            THEN NULL
            ELSE -op.open_interest * gp.gamma * POWER(gp.underlying_price, 2)
       END AS put_gex
FROM minute_spots r
CROSS APPLY (
    SELECT higher.strike
    FROM (
        SELECT /*+ INDEX(k TDO_GREEKS_ALL_1M_RAW_PK) */ DISTINCT k.strike
        FROM TDO_GREEKS_ALL_1M_RAW k
        WHERE k.symbol = r.option_symbol
          AND k.datetime = r.stamp
          AND k.exp_date = r.expiration
          AND k.strike > r.spot
        ORDER BY k.strike
    ) higher
    WHERE ROWNUM <= r.strikes
    UNION ALL
    SELECT lower.strike
    FROM (
        SELECT /*+ INDEX_DESC(k TDO_GREEKS_ALL_1M_RAW_PK) */ DISTINCT k.strike
        FROM TDO_GREEKS_ALL_1M_RAW k
        WHERE k.symbol = r.option_symbol
          AND k.datetime = r.stamp
          AND k.exp_date = r.expiration
          AND k.strike < r.spot
        ORDER BY k.strike DESC
    ) lower
    WHERE ROWNUM <= r.strikes
    UNION ALL
    SELECT k.strike
    FROM TDO_GREEKS_ALL_1M_RAW k
    WHERE k.symbol = r.option_symbol
      AND k.datetime = r.stamp
      AND k.exp_date = r.expiration
      AND k.strike = r.spot
      AND ROWNUM = 1
) c
LEFT JOIN TDO_GREEKS_ALL_1M_RAW gc ON gc.symbol = r.option_symbol
                               AND gc.datetime = r.stamp
                               AND gc.exp_date = r.expiration
                               AND gc.strike = c.strike
                               AND gc.right = 'C'
LEFT JOIN TDO_OPEN_INTEREST_RAW oc ON oc.symbol = r.option_symbol
                                AND oc.t_date = r.oi_date
                                AND oc.exp_date = r.expiration
                                AND oc.strike = c.strike
                                AND oc.right = 'C'
LEFT JOIN TDO_GREEKS_ALL_1M_RAW gp ON gp.symbol = r.option_symbol
                               AND gp.datetime = r.stamp
                               AND gp.exp_date = r.expiration
                               AND gp.strike = c.strike
                               AND gp.right = 'P'
LEFT JOIN TDO_OPEN_INTEREST_RAW op ON op.symbol = r.option_symbol
                                AND op.t_date = r.oi_date
                                AND op.exp_date = r.expiration
                                AND op.strike = c.strike
                                AND op.right = 'P'
ORDER BY r.underlying, r.stamp, c.strike
"""

UNDERLYING_SQL = """
WITH requests AS (
    SELECT j.symbol,
           CAST(j.start_at AS DATE) AS start_at,
           CAST(j.end_at AS DATE) AS end_at
    FROM JSON_TABLE(:requests, '$[*]' COLUMNS (
        symbol VARCHAR2(10) PATH '$.symbol' ERROR ON ERROR,
        start_at TIMESTAMP PATH '$.start' ERROR ON ERROR,
        end_at TIMESTAMP PATH '$.end' ERROR ON ERROR
    )) j
), minute_offsets AS (
    SELECT LEVEL - 1 AS minute_offset
    FROM dual
    CONNECT BY LEVEL <= 391
), requested_minutes AS (
    SELECT /*+ NO_MERGE(r) LEADING(r s m n) USE_NL(s m) INDEX(m OPT_MARKET_DATE_MV_PK) */
           r.symbol AS underlying,
           s.symbol AS option_symbol,
           CAST(m.t_date + (570 + n.minute_offset) / 1440 AS TIMESTAMP) AS stamp
    FROM requests r
    JOIN OPT_SYMBOL s ON s.underlying_symbol = r.symbol
    JOIN OPT_MARKET_DATE_MV m ON m.symbol = s.symbol
                           AND m.t_date >= r.start_at
                           AND m.t_date < r.end_at
    CROSS JOIN minute_offsets n
)
SELECT /*+ NO_PARALLEL */ r.underlying AS symbol,
       r.stamp AS datetime,
       (SELECT /*+ NO_UNNEST INDEX(g TDO_GREEKS_ALL_1M_RAW_PK) */ g.underlying_price
        FROM TDO_GREEKS_ALL_1M_RAW g
        WHERE g.symbol = r.option_symbol
          AND g.datetime = r.stamp
          AND g.underlying_price > 0
          AND ROWNUM = 1) AS price
FROM requested_minutes r
ORDER BY r.underlying, r.stamp
"""


OPTION_SQL = """
WITH request_times AS (
    SELECT j.trade_index,
           j.symbol,
           j.direction,
           j.option_right,
           j.strike,
           j.expiration,
           j.start_at,
           j.end_at - j.start_at AS duration
    FROM JSON_TABLE(:requests, '$[*]' COLUMNS (
        trade_index NUMBER PATH '$.trade_index' ERROR ON ERROR,
        symbol VARCHAR2(10) PATH '$.symbol' ERROR ON ERROR,
        direction VARCHAR2(5) PATH '$.direction' ERROR ON ERROR,
        option_right VARCHAR2(1) PATH '$.right' ERROR ON ERROR,
        strike NUMBER PATH '$.strike' ERROR ON ERROR,
        expiration DATE PATH '$.expiration' ERROR ON ERROR,
        start_at TIMESTAMP PATH '$.start' ERROR ON ERROR,
        end_at TIMESTAMP PATH '$.end' ERROR ON ERROR
    )) j
), requests AS (
    SELECT r.*,
           GREATEST(1, CEIL(EXTRACT(DAY FROM r.duration) * 1440
                         + EXTRACT(HOUR FROM r.duration) * 60
                         + EXTRACT(MINUTE FROM r.duration)
                         + EXTRACT(SECOND FROM r.duration) / 60)) AS minute_count
    FROM request_times r
), minute_offsets AS (
    SELECT LEVEL - 1 AS minute_offset
    FROM dual
    CONNECT BY LEVEL <= 1440
), requested_minutes AS (
    SELECT r.trade_index,
           r.direction,
           r.option_right,
           r.strike,
           r.expiration,
           s.symbol AS option_symbol,
           r.start_at + NUMTODSINTERVAL(n.minute_offset, 'MINUTE') AS stamp
    FROM requests r
    JOIN OPT_SYMBOL s ON s.underlying_symbol = r.symbol
    JOIN minute_offsets n ON n.minute_offset < r.minute_count
)
SELECT /*+ NO_PARALLEL LEADING(r) USE_NL(g) INDEX(g TDO_GREEKS_ALL_1M_RAW_PK) */
       r.trade_index,
       g.datetime,
       r.direction,
       CASE r.option_right WHEN 'C' THEN 'call' ELSE 'put' END AS right,
       g.strike,
       g.bid,
       g.ask,
       (g.bid + g.ask) / 2 AS mid,
       g.delta
FROM requested_minutes r
JOIN TDO_GREEKS_ALL_1M_RAW g ON g.symbol = r.option_symbol
                         AND g.datetime = r.stamp
                         AND g.exp_date = r.expiration
                         AND g.strike = r.strike
                         AND g.right = r.option_right
ORDER BY r.trade_index, g.datetime, r.direction, r.option_right, g.strike
"""
