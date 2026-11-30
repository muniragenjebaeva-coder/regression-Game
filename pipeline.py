import pandas as pd, numpy as np, json
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

raw = pd.read_csv('data/Ice-cream-sales-dataset.csv'); rep = {'raw_rows': len(raw)}
df = raw.drop_duplicates().copy(); rep['duplicates'] = len(raw) - len(df)
# Rainfall: "12.3mm" strings -> category (cutoffs calibrated on sales residuals); NaN = no rain
mm = df.Rainfall_Intensity.str.extract(r'^([\d.]+)mm$')[0].astype(float)
rep['mm_strings'] = int(mm.notna().sum())
df['Rainfall_Intensity'] = np.where(mm.notna(), pd.cut(mm, [-1, 17.5, 27.5, 37.5, 1e9], labels=['Light','Moderate','Heavy','Extreme']).astype(object), df.Rainfall_Intensity)
df['Rainfall_Intensity'] = df.Rainfall_Intensity.fillna('None'); df.loc[df.Rainfall_Intensity=='nan','Rainfall_Intensity']='None'
# impossible sensor values -> NaN (imputed later inside the pipeline, train-fit only)
bad_t = ~df.Temperature.between(-10, 50) & df.Temperature.notna(); rep['bad_temperature'] = int(bad_t.sum()); df.loc[bad_t, 'Temperature'] = np.nan
bad_h = ~df.Humidity.between(0, 100) & df.Humidity.notna(); rep['bad_humidity'] = int(bad_h.sum()); df.loc[bad_h, 'Humidity'] = np.nan
# target: drop missing, then drop robust outliers (cubic-in-temperature fit, since sales are U-shaped)
rep['missing_target'] = int(df.Sales_Revenue.isna().sum()); df = df.dropna(subset=['Sales_Revenue'])
ok = df.Temperature.notna(); c = np.polyfit(df.Temperature[ok], df.Sales_Revenue[ok], 3)
res = df.Sales_Revenue - np.polyval(c, df.Temperature.fillna(df.Temperature.median()))
mad = (res - res.median()).abs().median(); out = (res - res.median()).abs() > 8 * 1.4826 * mad
rep['sales_outliers'] = int(out.sum()); df = df[~out].reset_index(drop=True)
rep['nan_to_impute'] = {k: int(v) for k, v in df.isna().sum().items() if v}; rep['clean_rows'] = len(df)
assert df.Sales_Revenue.notna().all() and df.Rainfall_Intensity.isin(['None','Light','Moderate','Heavy','Extreme']).all()
df.to_csv('data/ice_cream_clean.csv', index=False)

X, y = df.drop(columns='Sales_Revenue'), df.Sales_Revenue
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
pre = lambda: ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), ['Temperature', 'Humidity']),
    ('rain', OrdinalEncoder(categories=[['None','Light','Moderate','Heavy','Extreme']]), ['Rainfall_Intensity']),
    ('wk', 'passthrough', ['Is_Weekend'])])
models = {'Linear': LinearRegression(),
  'Polynomial': Pipeline([('poly', PolynomialFeatures(3, include_bias=False)), ('lr', LinearRegression())]),
  'Decision Tree': DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=42),
  'KNN': KNeighborsRegressor(n_neighbors=15, weights='distance'),
  'Random Forest': RandomForestRegressor(300, min_samples_leaf=5, n_jobs=-1, random_state=42)}
rows, preds = [], {}
for n, m in models.items():
    p = Pipeline([('pre', pre()), ('model', m)]).fit(Xtr, ytr); pr = p.predict(Xte); preds[n] = pr
    rows.append((n, mean_absolute_error(yte, pr), mean_squared_error(yte, pr) ** .5))
tab = pd.DataFrame(rows, columns=['Model', 'MAE', 'RMSE']).sort_values('RMSE').round(2); print(rep); print(tab.to_string(index=False))
print('Best by MAE:', tab.sort_values('MAE').Model.iloc[0], '| by RMSE:', tab.Model.iloc[0])
# game cards: real held-out rows with all raw inputs present, spread across temperature
t = Xte.assign(y=yte.values, **{k: v for k, v in preds.items()}).dropna(subset=['Temperature', 'Humidity']).sort_values('Temperature')
t = t[(t.Temperature > -4) & (t.Temperature < 40)]
pick = t.iloc[np.linspace(0, len(t) - 1, 12).astype(int)].sample(frac=1, random_state=7)
cards = [[round(r.Temperature,1), round(r.Humidity), r.Rainfall_Intensity, int(r.Is_Weekend), round(r.y)] + [round(r[k]) for k in models] for _, r in pick.iterrows()]
json.dump({'rep': rep, 'tab': tab.to_dict('records'), 'cards': cards, 'order': list(models)}, open('game_data.json', 'w'))
