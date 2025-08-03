class MarginTradeModified:
    def __init__(self, balance):
        self.balance = balance
        self.position = "Hold"
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = None
        self.open_deal_price = None
        self.leverage = 1  # Default leverage
        # New parameters for TP and SL
        self.max_tp_percentage = 1
        self.max_sl_percentage = 1
        self.take_profit_price = None
        self.stop_loss_price = None

    def close_position(self, close_price):
        """Close the current position and update the balance."""
        profit_or_loss = 0
        if self.position == "Long":
            profit_or_loss = self.position_size * (close_price - self.open_deal_price) / self.open_deal_price
        elif self.position == "Short":
            profit_or_loss = self.position_size * (self.open_deal_price - close_price) / self.open_deal_price
        self.balance += profit_or_loss
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = None
        self.position = "Hold"
        self.open_deal_price = None
        self.leverage = 1

    def average_entry_price(self, new_margin, new_open_price):
        """Average the entry price when adding to a position."""
        total_margin = self.margin + new_margin
        if total_margin == 0:  # Avoid division by zero
            return self.open_deal_price
        return (self.margin * self.open_deal_price + new_margin * new_open_price) / total_margin

    def calculate_liquidation_price(self, open_price, leverage):
        """Calculate the liquidation price based on the position and leverage."""
        if self.position == "Long":
            return (open_price * leverage) / (leverage + 1)
        elif self.position == "Short":
            return (open_price * leverage) / (leverage - 1)
        return None


    def trade(self, open_price, high_price, low_price, trade_volume, leverage, tp_ratio, sl_ratio):
        position_opened = 0  # Flag to track if a position was opened
        position_closed = 0  # Flag to track if a position was closed

        # Calculate the available balance (total balance minus the margin)
        available_balance = self.balance - abs(self.margin)

        # If the trader decides to open a position in the opposite direction, close the current position first
        if (trade_volume < 0 and self.position == "Long") or (trade_volume > 0 and self.position == "Short"):
            self.close_position(open_price)
        # Check for position opening
        if trade_volume != 0:
            position_opened = 1

        # Determine position type: Long, Short, or Hold and update the position details
        new_trade_margin = available_balance * trade_volume

        if trade_volume < 0:
            if self.position == "Short":
                # Average the entry price and increase the position size
                self.open_deal_price = self.average_entry_price(new_margin=new_trade_margin, new_open_price=open_price)
                self.margin += new_trade_margin
                self.position_size = self.margin * self.leverage  # Use the original leverage for the position
                self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, self.leverage)
            else:
                self.position = "Short"
                self.margin = new_trade_margin
                self.position_size = self.margin * leverage
                if leverage not in [0, 1]:
                    self.liquidation_price = self.calculate_liquidation_price(open_price, leverage)
                self.open_deal_price = open_price
                self.leverage = leverage  # Update the leverage for the new position
        elif trade_volume > 0:
            if self.position == "Long":
                # Average the entry price and increase the position size
                self.open_deal_price = self.average_entry_price(new_margin=new_trade_margin, new_open_price=open_price)
                self.margin += new_trade_margin
                self.position_size = self.margin * self.leverage  # Use the original leverage for the position
                self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, self.leverage)
            else:
                self.position = "Long"
                self.margin = new_trade_margin
                self.position_size = self.margin * leverage
                if leverage not in [0, 1]:
                    self.liquidation_price = self.calculate_liquidation_price(open_price, leverage)
                self.open_deal_price = open_price
                self.leverage = leverage  # Update the leverage for the new position

        # Calculating TP and SL based on provided ratios and updating them
        if tp_ratio > 0:
            self.take_profit_price = open_price * (1 + tp_ratio * self.max_tp_percentage)
        else:
            self.take_profit_price = None
        if sl_ratio < 0:
            self.stop_loss_price = open_price * (1 + sl_ratio * self.max_sl_percentage)
        else:
            self.stop_loss_price = None

        # Check for position closing (due to TP/SL or direct closing)
        if (self.position == "Long" and
                ((self.take_profit_price and high_price >= self.take_profit_price) or
                 (self.stop_loss_price and low_price <= self.stop_loss_price))):
            self.close_position(
                high_price if self.take_profit_price and high_price >= self.take_profit_price else low_price)
            position_closed = 1
        elif (self.position == "Short" and
              ((self.take_profit_price and low_price <= self.take_profit_price) or
               (self.stop_loss_price and high_price >= self.stop_loss_price))):
            self.close_position(
                low_price if self.take_profit_price and low_price <= self.take_profit_price else high_price)
            position_closed = 1

        # Check if the position was liquidated
        if (self.liquidation_price is not None
            and ((self.position == "Long" and low_price <= self.liquidation_price)
                 or (self.position == "Short" and high_price >= self.liquidation_price))):
            self.balance -= abs(self.margin)  # Loss of the entire margin
            self.margin = 0
            self.status = "Liquidated"
            self.liquidation_price = None
            self.position = "Hold"
            self.leverage = 1
        else:
            self.status = "Safe"

        return {
            "Balance": self.balance,
            "Position": self.position,
            "Margin": self.margin,
            "Position Size": self.position_size,
            "Liquidation Price": self.liquidation_price,
            "Take Profit Price": self.take_profit_price,
            "Stop Loss Price": self.stop_loss_price,
            "Position Opened": position_opened,
            "Position Closed": position_closed,
            "self.status": self.status
        }


# Testing again
trader_modified = MarginTradeModified(balance=1000)

print(trader_modified.trade(100, 105, 95, 0.5, 10, 0.5, -0.5))
print(trader_modified.trade(102, 108, 97, 0.3, 5, 0.8, -0.3))  # Increase the long position
print(trader_modified.trade(104, 108, 97, -0.5, 5, 0.4, -0.6))  # Change to short position
print(trader_modified.trade(97, 98, 90, 0, 5, 0.1, -0.1))

