# Ice Cream Drag 3D 🏎️🍦

3D o‘yin: 5 ta rangli mashina = 5 ta regressiya modeli (Linear, Polynomial, Decision Tree, KNN, Random Forest).
Mashina qanchalik tez bo‘lsa, model shunchalik aniq. Natijalar MAE va RMSE bo‘yicha taqqoslanadi.

## O‘yinni ochish
`index.html` ni brauzerda oching yoki GitHub Pages orqali ishga tushiring (Three.js r128, CDN orqali).

## ML pipeline
```bash
pip install -r requirements.txt
python pipeline.py
```
`pipeline.py` datasetni tozalaydi (dublikatlar, "12.3mm" matnlari, mumkin bo‘lmagan harorat, sotuv chiqishlari, NaN),
80/20 bo‘ladi (seed 42) va 5 ta modelni sklearn Pipeline bilan o‘qitadi.

| Model | MAE | RMSE |
|---|---|---|
| Random Forest | 45.27 | 59.87 |
| Polynomial (deg 3) | 42.62 | 61.20 |
| KNN | 50.75 | 71.34 |
| Decision Tree | 57.00 | 75.56 |
| Linear | 205.87 | 252.05 |

O‘yindagi raqamlar `index.html` ichiga oldindan hisoblangan holda joylangan (brauzerda modellar o‘qitilmaydi).
