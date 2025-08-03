import asyncio
import websockets
import requests
import json
import datetime
import time
import threading
import math

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go

# =============================================================================
# Г И П Е Р П А Р А М Е Т Р Ы  (можно вынести в отдельный config.py)
# =============================================================================

SYMBOL = "APTUSDT"
"""
Торговая пара на Binance. 
Должна совпадать с тем, что вы смотрите в мобильном приложении (например, APTUSDT).
"""

DEPTH_LIMIT = 1000
"""
Глубина книги ордеров при первичном запросе (REST).
Возможные значения: 100, 500, 1000, 5000 (зависит от ограничений API).
"""

WS_BASE_URL = "wss://stream.binance.com:9443/ws"
"""
Базовый URL для WebSocket-подключения к Binance Spot.
"""

REST_BASE_URL = "https://api.binance.com/api/v3"
"""
Базовый URL для REST-запросов (снимок книги ордеров).
"""

WS_RECONNECT_DELAY_SEC = 5
"""
Задержка (в секундах) перед повторным запросом snapshot и переподключением к WebSocket,
если произошёл разрыв или рассинхронизация (пропущены обновления).
"""

MAX_DATA_POINTS = 200
"""
Максимальное количество последних точек, которые храним и отображаем на графике.
"""

GRAPH_UPDATE_INTERVAL_MS = 1000
"""
Частота (в миллисекундах), с которой Dash будет обновлять график.
"""

AGGREGATE_PRICE_STEP = 0.1
"""
Шаг агрегации цен. Например, 0.1 означает округление цен до ближайших значений с шагом 0.1.
"""

WINDOW_SIZE = 15
"""
Размер окна (количество шагов). Например, при WINDOW_SIZE = 15 и AGGREGATE_PRICE_STEP = 0.1
окно будет охватывать 15 интервалов, где центральное окно определяется по текущей цене.
В итоге, если текущая цена 5.374, текущее окно будет [5.3,5.4], нижняя граница 4.6 и верхняя 6.1.
"""

# =============================================================================
# Глобальные структуры для локальной книги ордеров
# =============================================================================
orderbook_bids = {}  # price -> volume
orderbook_asks = {}  # price -> volume
last_update_id = None

# Хранилище для данных графика
# Теперь каждая точка имеет ключи: time, ratio (общий), window_ratio (в окне)
data_points = []

# -----------------------------------------------------------------------------
# Вспомогательная функция для агрегации цен по заданному шагу (опционально)
# -----------------------------------------------------------------------------
def aggregate_orderbook_by_step(bids_dict, asks_dict, step):
    if step is None or step <= 0:
        return bids_dict, asks_dict  # Без изменений

    from collections import defaultdict
    agg_bids = defaultdict(float)
    agg_asks = defaultdict(float)

    def round_price(price):
        return round(price / step) * step

    for p, v in bids_dict.items():
        new_p = round_price(p)
        agg_bids[new_p] += v

    for p, v in asks_dict.items():
        new_p = round_price(p)
        agg_asks[new_p] += v

    return dict(agg_bids), dict(agg_asks)

# -----------------------------------------------------------------------------
# 1) Получаем снимок книги ордеров (REST)
# -----------------------------------------------------------------------------
def get_orderbook_snapshot(symbol=SYMBOL, limit=DEPTH_LIMIT):
    url = f"{REST_BASE_URL}/depth"
    params = {"symbol": symbol, "limit": limit}
    resp = requests.get(url, params=params, timeout=5)
    data = resp.json()
    return data

# -----------------------------------------------------------------------------
# 2) Инициализация локальной книги ордеров из snapshot
# -----------------------------------------------------------------------------
def init_local_orderbook(snapshot):
    global orderbook_bids, orderbook_asks, last_update_id
    orderbook_bids.clear()
    orderbook_asks.clear()
    bids = snapshot.get("bids", [])
    asks = snapshot.get("asks", [])
    last_update_id = snapshot["lastUpdateId"]
    for bid in bids:
        price = float(bid[0])
        volume = float(bid[1])
        if volume > 0:
            orderbook_bids[price] = volume
    for ask in asks:
        price = float(ask[0])
        volume = float(ask[1])
        if volume > 0:
            orderbook_asks[price] = volume

# -----------------------------------------------------------------------------
# 3) Применение diff-обновления (из WebSocket)
# -----------------------------------------------------------------------------
def apply_diff_update(data):
    global orderbook_bids, orderbook_asks, last_update_id
    U = data["U"]  # первый update ID в пакете
    u = data["u"]  # последний update ID в пакете
    if u <= last_update_id:
        return
    if U > last_update_id + 1:
        print("Пропуск обновлений. Нужно пересинхронизировать книгу ордеров.")
        last_update_id = None
        return
    for bid in data.get("b", []):
        price = float(bid[0])
        volume = float(bid[1])
        if volume == 0:
            orderbook_bids.pop(price, None)
        else:
            orderbook_bids[price] = volume
    for ask in data.get("a", []):
        price = float(ask[0])
        volume = float(ask[1])
        if volume == 0:
            orderbook_asks.pop(price, None)
        else:
            orderbook_asks[price] = volume
    last_update_id = u

# -----------------------------------------------------------------------------
# 4) Вычисление общего Green % (по всей книге ордеров)
# -----------------------------------------------------------------------------
def compute_green_ratio():
    agg_bids, agg_asks = aggregate_orderbook_by_step(orderbook_bids, orderbook_asks, AGGREGATE_PRICE_STEP)
    total_bids = sum(agg_bids.values())
    total_asks = sum(agg_asks.values())
    total = total_bids + total_asks
    if total == 0:
        return 0.0
    return (total_bids / total) * 100.0

# -----------------------------------------------------------------------------
# 4b) Получение текущей цены как среднее значение между лучшим бидом и лучшей аской
# -----------------------------------------------------------------------------
def get_current_price():
    if orderbook_bids and orderbook_asks:
        best_bid = max(orderbook_bids.keys())
        best_ask = min(orderbook_asks.keys())
        return (best_bid + best_ask) / 2
    return None

# -----------------------------------------------------------------------------
# 4c) Вычисление Green % внутри ценового окна
# -----------------------------------------------------------------------------
def compute_window_green_ratio():
    current_price = get_current_price()
    if current_price is None:
        return 0.0
    # Определяем нижнюю границу текущего окна (по принципу floor)
    current_window_lower = math.floor(current_price / AGGREGATE_PRICE_STEP) * AGGREGATE_PRICE_STEP
    half_windows = WINDOW_SIZE // 2  # например, 7, если WINDOW_SIZE=15
    lower_bound = current_window_lower - half_windows * AGGREGATE_PRICE_STEP
    upper_bound = current_window_lower + AGGREGATE_PRICE_STEP + half_windows * AGGREGATE_PRICE_STEP
    # Фильтруем ордера в заданном диапазоне [lower_bound, upper_bound)
    total_bids = sum(volume for price, volume in orderbook_bids.items() if lower_bound <= price < upper_bound)
    total_asks = sum(volume for price, volume in orderbook_asks.items() if lower_bound <= price < upper_bound)
    total = total_bids + total_asks
    if total == 0:
        return 0.0
    return (total_bids / total) * 100.0

# -----------------------------------------------------------------------------
# 5) Асинхронная функция для чтения WebSocket diff-потока
# -----------------------------------------------------------------------------
async def listen_orderbook_stream(symbol=SYMBOL):
    global last_update_id, data_points
    stream_url = f"{WS_BASE_URL}/{symbol.lower()}@depth"
    print("Подключение к WebSocket:", stream_url)
    async with websockets.connect(stream_url) as websocket:
        while True:
            try:
                msg = await websocket.recv()
                data = json.loads(msg)
                if "u" in data and "U" in data:
                    apply_diff_update(data)
                    if last_update_id is None:
                        break
                    # Вычисляем оба соотношения
                    overall_ratio = compute_green_ratio()
                    window_ratio = compute_window_green_ratio()
                    data_points.append({
                        "time": datetime.datetime.now(),
                        "ratio": overall_ratio,
                        "window_ratio": window_ratio
                    })
            except websockets.ConnectionClosed:
                print("WebSocket соединение закрыто.")
                break
            except Exception as e:
                print("Ошибка в WebSocket-потоке:", e)
                break

# -----------------------------------------------------------------------------
# 6) Фоновый поток: поддерживает локальную книгу ордеров
# -----------------------------------------------------------------------------
def orderbook_background_worker():
    global last_update_id
    while True:
        try:
            snapshot = get_orderbook_snapshot(SYMBOL, DEPTH_LIMIT)
            init_local_orderbook(snapshot)
            print(f"[{SYMBOL}] Snapshot получен. LastUpdateId={last_update_id}")
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(listen_orderbook_stream(SYMBOL))
            if last_update_id is None:
                print("Требуется повторная инициализация снимка...")
                loop.close()
                asyncio.set_event_loop(None)
                time.sleep(WS_RECONNECT_DELAY_SEC)
                continue
            print("Переподключение через", WS_RECONNECT_DELAY_SEC, "сек...")
            loop.close()
            asyncio.set_event_loop(None)
            time.sleep(WS_RECONNECT_DELAY_SEC)
        except Exception as e:
            print("Ошибка в background_worker:", e)
            time.sleep(WS_RECONNECT_DELAY_SEC)

# -----------------------------------------------------------------------------
# 7) Dash-приложение для визуализации двух линий
# -----------------------------------------------------------------------------
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1(f"График соотношения на Binance [{SYMBOL}]"),
    dcc.Graph(id='live-ratio-graph', animate=False),
    dcc.Interval(
        id='interval-component',
        interval=GRAPH_UPDATE_INTERVAL_MS,
        n_intervals=0
    ),
    html.Div([
        html.Label("Частота обновления графика (мс):"),
        dcc.Input(
            id='update-interval',
            type='number',
            value=GRAPH_UPDATE_INTERVAL_MS,
            min=100,
            step=100
        )
    ], style={'padding': '10px'})
])

@app.callback(
    Output('interval-component', 'interval'),
    Input('update-interval', 'value')
)
def update_interval(new_interval):
    return new_interval

@app.callback(
    Output('live-ratio-graph', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_graph_live(n):
    global data_points
    data_points = data_points[-MAX_DATA_POINTS:]
    times = [dp["time"] for dp in data_points]
    overall_ratios = [dp["ratio"] for dp in data_points]
    window_ratios = [dp["window_ratio"] for dp in data_points]
    trace_overall = go.Scatter(
        x=times,
        y=overall_ratios,
        name="Общее соотношение (Green %)",
        mode='lines+markers',
        line=dict(color='green')
    )
    trace_window = go.Scatter(
        x=times,
        y=window_ratios,
        name="Соотношение в окне",
        mode='lines+markers',
        line=dict(color='blue')
    )
    layout = go.Layout(
        title="Соотношение ордеров (Green %) и в окне",
        xaxis=dict(title="Время"),
        yaxis=dict(title="Процент", range=[0, 100]),
        margin=dict(l=40, r=30, t=40, b=30)
    )
    return go.Figure(data=[trace_overall, trace_window], layout=layout)

# -----------------------------------------------------------------------------
# Запуск фонового потока + Dash
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    worker_thread = threading.Thread(
        target=orderbook_background_worker,
        daemon=True
    )
    worker_thread.start()
    app.run_server(debug=True)