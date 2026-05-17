import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

hours = np.random.randint(0, 24, n)
day_types = np.random.choice([0, 1], n)  # 0 = weekday, 1 = weekend
weathers = np.random.choice([0, 1, 2], n)  # 0 = clear, 1 = rain, 2 = fog
vehicle_counts = np.random.randint(10, 500, n)

labels = []
for i in range(n):
    h = hours[i]
    d = day_types[i]
    w = weathers[i]
    v = vehicle_counts[i]

    score = 0
    if 8 <= h <= 10 or 17 <= h <= 20:
        score += 2
    elif 11 <= h <= 16:
        score += 1
    if d == 0:
        score += 1
    if w == 1:
        score += 1
    if w == 2:
        score += 1
    if v > 350:
        score += 2
    elif v > 200:
        score += 1

    if score >= 4:
        labels.append(2)   # Heavy
    elif score >= 2:
        labels.append(1)   # Medium
    else:
        labels.append(0)   # Low

df = pd.DataFrame({
    'hour': hours,
    'day_type': day_types,
    'weather': weathers,
    'vehicle_count': vehicle_counts,
    'traffic': labels
})

df.to_csv('traffic_data.csv', index=False)
print("Dataset created: traffic_data.csv")
print(df['traffic'].value_counts().rename({0:'Low', 1:'Medium', 2:'Heavy'}))