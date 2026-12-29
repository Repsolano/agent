import numpy as np
import timesfm

model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
model.compile(
    timesfm.ForecastConfig(
        max_context=512,
        max_horizon=64,
        normalize_inputs=True,
        infer_is_positive=True,
    )
)

from datetime import date, timedelta
import matplotlib.pyplot as plt

ITEM, STOCK, HORIZON = "Indomie Goreng", 80, 30

# 180 days of SAMPLE sales with a weekly pattern (higher on weekends)
today = date.today()
past_days = [today - timedelta(days=180 - i) for i in range(180)]
future_days = [today + timedelta(days=i) for i in range(HORIZON)]
rng = np.random.default_rng(0)
sales = np.array([10 + 4 * (d.weekday() >= 5) for d in past_days]) + rng.normal(0, 1, 180)

point, quantiles = model.forecast(horizon=HORIZON, inputs=[sales])
forecast = point[0]
low, high = quantiles[0][:, 1], quantiles[0][:, 9]   # 10% and 90% estimates

# Calculations are done in code, so the explanation matches the numbers
total = float(forecast.sum())
recent = float(sales[-30:].mean())
cumulative = np.cumsum(forecast)
order_qty = max(0, int(np.ceil(total - STOCK)))

if cumulative[-1] >= STOCK:
    runout = int(np.argmax(cumulative >= STOCK)) + 1
    stock_text = f"Your {STOCK} units should run out on day {runout} ({future_days[runout - 1]:%d %b})."
else:
    stock_text = f"Your {STOCK} units should last more than {HORIZON} days."

print(f"""
FORECAST FOR {ITEM} (sample data)
- Expected sales, next {HORIZON} days: about {total:.0f} units
- Average per day: {forecast.mean():.1f} (last 30 days: {recent:.1f})
- {stock_text}
- Suggested order to cover {HORIZON} days: {order_qty} units
""")

plt.figure(figsize=(11, 5))
plt.plot(past_days[-60:], sales[-60:], label="Actual sales (last 60 days)")
plt.plot(future_days, forecast, label="Forecast")
plt.fill_between(future_days, low, high, alpha=0.25, label="Likely daily range (10% to 90%)")
plt.title(f"{ITEM}: daily sales and {HORIZON}-day forecast (sample data)")
plt.ylabel("Units sold per day")
plt.legend()
plt.gcf().autofmt_xdate()
plt.tight_layout()
plt.savefig("forecast.png", dpi=150)
plt.show()