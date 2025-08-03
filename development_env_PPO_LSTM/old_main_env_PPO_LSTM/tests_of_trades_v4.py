import numpy as np


class MarginTrade:
    def __init__(self, balance):
        self.balance = balance
        self.position = "Hold"
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.open_deal_price = None
        self.leverage = 1  # Default leverage
        self.status = "Safe"
        self.trade_volume = 0

        self.max_single_margin = 1000

    def close_position(self, close_deal_price):
        """Close the current position and update the balance."""
        profit_or_loss = 0
        if self.position == "Long":
            profit_or_loss = self.position_size * (close_deal_price - self.open_deal_price) / self.open_deal_price
        elif self.position == "Short":
            profit_or_loss = self.position_size * (self.open_deal_price - close_deal_price) / self.open_deal_price
        self.balance += profit_or_loss

        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.position = "Hold"
        self.open_deal_price = None
        self.leverage = 1
        self.trade_volume = 0

        self.status = "Closed position"

    def average_entry_price(self, new_margin, new_open_price):
        """Average the entry price when adding to a position."""
        total_margin = self.margin + new_margin
        # if total_margin == 0:  # Avoid division by zero
        #     return "total_margin = 0"
        return (self.margin * self.open_deal_price + new_margin * new_open_price) / total_margin

    def calculate_liquidation_price(self, open_new_deal_price, new_leverage):
        """Calculate the liquidation price based on the position and leverage."""
        if self.position == "Long":
            self.liquidation_price = (open_new_deal_price * new_leverage) / (new_leverage + 1)
        elif self.position == "Short" and self.leverage not in [0, 1]:
            self.liquidation_price = (open_new_deal_price * new_leverage) / (new_leverage - 1)
        else:
            self.liquidation_price = 2*open_new_deal_price
        return self.liquidation_price

    def check_liquidation_isol_margin(self):
        """ Проверка на ликвидацию, и ликвидация изолированной маржи при необходимости """
        if (self.liquidation_price != 0
                and ((self.position == "Long" and self.low_price <= self.liquidation_price)
                     or (self.position == "Short" and self.high_price >= self.liquidation_price))):
            self.balance -= abs(self.margin)

            self.margin = 0
            self.position_size = 0
            self.liquidation_price = 0
            self.position = "Hold"
            self.open_deal_price = None
            self.leverage = 1
            self.trade_volume = 0

            self.status = "Liquidated"
        else:
            self.status = "Safe"

    def calculate_drawdown(self, open_new_deal_price):
        if self.position == "Short":
            return ((self.high_price - open_new_deal_price) * abs(self.margin))/(self.balance * open_new_deal_price)
        elif self.position == "Long":
            return ((open_new_deal_price - self.low_price) * abs(self.margin))/(self.balance * open_new_deal_price)
        return 0

    def reward(self, prev_balance, open_new_deal_price):
        R_t = self.balance - prev_balance
        D_t = self.calculate_drawdown(open_new_deal_price) if self.trade_volume != 0 else 0
        I_t = 1 if self.trade_volume == 0 else 0
        beta = 0.1
        lambda_ = 0.5
        theta = 0.5 if self.leverage not in [0, 1] else 0
        mu = 1e-8
        Z = -0.1   # Штраф за бездействие

        reward = beta * R_t - lambda_ * D_t - theta * self.leverage + I_t * Z

        return reward

    def trade(self, high_price, low_price, close_price, new_trade_volume, new_leverage):
        """Блок: расчеты уже открытой в прошлом шаге сделки """
        new_leverage = 1 if new_leverage == 0 else 1
        prev_balance = self.balance     # Предыдущий баланс для "reward"

        self.high_price = float(high_price)
        self.low_price = float(low_price)

        # Проверка на ликвидацию, и ликвидация изолированной маржи при необходимости
        self.check_liquidation_isol_margin()

        # Закрытие открытой сделки при необходимости
        open_new_deal_price = float(close_price)
        if (new_trade_volume < 0 and self.position == "Long") or (new_trade_volume > 0 and self.position == "Short"):
            self.close_position(open_new_deal_price)

        # Расчет награды совершенного действия
        reward = self.reward(prev_balance, open_new_deal_price)

        """ Блок: усреднение, если то же направление,или закрытие старой и открытие новой сделки """

        self.trade_volume = new_trade_volume
        available_balance = self.balance - abs(self.margin)     # Доступный баланс
        new_trade_margin = available_balance * self.trade_volume

        if abs(new_trade_margin) > self.max_single_margin:
            new_trade_margin = self.max_single_margin

        if self.trade_volume < 0:
            if self.position == "Short":    # Усреднение Short:
                self.open_deal_price = self.average_entry_price(new_margin=new_trade_margin,
                                                                new_open_price=open_new_deal_price)
                self.margin += new_trade_margin
                self.position_size = self.margin * self.leverage
                self.calculate_liquidation_price(self.open_deal_price, self.leverage)
            else:
                self.position = "Short"     # Открытие Short
                self.margin = self.balance * self.trade_volume
                self.position_size = self.margin * new_leverage
                self.open_deal_price = open_new_deal_price
                self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
                self.leverage = new_leverage
        elif self.trade_volume > 0:
            if self.position == "Long":     # Усреднение Long:
                self.open_deal_price = self.average_entry_price(new_margin=new_trade_margin,
                                                                new_open_price=open_new_deal_price)
                self.margin += new_trade_margin
                self.position_size = self.margin * self.leverage
                if self.leverage not in [0, 1]:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
            else:
                self.position = "Long"  # Открытие Long:
                self.margin = self.balance * self.trade_volume
                self.position_size = self.margin * new_leverage
                self.open_deal_price = open_new_deal_price
                if new_leverage not in [0, 1]:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
                self.leverage = new_leverage

        self.status = "Liquidated and opened new" if self.status == "Liquidated" else self.status

        return {
            "Reward": reward,
            "Balance": self.balance,
            "Position": self.position,
            "Margin": self.margin,
            "Liquidation Price": self.liquidation_price,
            "Position Size": self.position_size,
            "Open deal Price": self.open_deal_price,
            "Status": self.status
        }


# The provided code should be complete and without any omissions now.
trader = MarginTrade(balance=1000)
print(trader.trade(105, 95, 100, 0.5, 0))
print(trader.trade(110, 91, 110, 0.5, 0))
print(trader.trade(108, 95, 104, -0.5, 0))
print(trader.trade(128, 97, 97, -0.5, 0))
print(trader.trade(98, 90, 100, 1, 0))

# print(trader.trade(0.105, 0.095, 0.100, 0.5, 10))
# print(trader.trade(0.110, 0.091, 0.110, 0.5, 5))
# print(trader.trade(0.108, 0.095, 0.104, -0.5, 4))
# print(trader.trade(0.128, 0.097, 0.097, -0.5, 5))
# print(trader.trade(0.098, 0.90, 0.100, 1, 5))
