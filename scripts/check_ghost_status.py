import sqlite3
import json

conn = sqlite3.connect('storage/trading_cache.db')
c = conn.cursor()
c.execute("SELECT value FROM kv_store WHERE key = 'state'")
row = c.fetchone()
if row and row[0]:
    st = json.loads(row[0])
    gt = st.get('ghost_trading', {})
    print('ghost_trading keys:', list(gt.keys()))
    print('ghost_trading total_profit:', gt.get('total_profit'))
    print('ghost_trading stable_bank:', gt.get('stable_bank'))
    print('sim_quote_balances:', gt.get('sim_quote_balances'))
    print('sim_native_balances:', gt.get('sim_native_balances'))
    print('active_exposure:', gt.get('active_exposure'))
    print('positions count:', len(gt.get('positions', {})))

c.execute("SELECT COUNT(*), SUM(gross_profit), SUM(fee_cost), SUM(net_profit) FROM trade_outcomes")
print('Total trade_outcomes (count, sum gross, sum fee, sum net):', c.fetchone())

# Check recent trade outcomes
c.execute("SELECT outcome_id, symbol, gross_profit, fee_cost, net_profit, details FROM trade_outcomes ORDER BY ts DESC LIMIT 5")
print('Recent 5 trade outcomes:')
for r in c.fetchall():
    print(' ', r[:5])

# Check agentresearch sessions balances / profits
c.execute("SELECT COUNT(*), AVG(simulated_balance_usd), SUM(simulated_balance_usd), AVG(pnl_usd) FROM agentresearch_ghosttradingsession")
print('AgentResearch ghost sessions (count, avg bal, sum bal, avg pnl):', c.fetchone())

# Check top sessions by simulated balance
c.execute("SELECT session_id, strategy_name, chain, symbol, initial_balance_usd, simulated_balance_usd, pnl_usd, trade_count, win_count, status FROM agentresearch_ghosttradingsession ORDER BY simulated_balance_usd DESC LIMIT 5")
print('Top 5 sessions by simulated_balance_usd:')
for r in c.fetchall():
    print(' ', r)
