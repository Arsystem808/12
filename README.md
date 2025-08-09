
# CapIntel AI (GPT-5 • Polygon ONLY V2)

- Только Polygon.io.
- Нормализация крипто-тикеров (BTCUSDT/BTC-USD/BTC/USD → X:BTCUSD).
- Принимаем статус `OK` и `DELAYED` (это исторические данные у Polygon).
- Фолбэк: если 60m пусто — берём дневки.
- Авто-горизонт и твой стиль текста.

Secrets:
```
OPENAI_API_KEY="sk-..."
POLYGON_API_KEY="YOUR_POLYGON_KEY"
```
Запуск:
```
pip install -r requirements.txt
streamlit run app.py
```
