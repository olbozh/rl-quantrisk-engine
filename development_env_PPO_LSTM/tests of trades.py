class MarginTrade:
    def __init__(self, balance):
        self.balance = balance
        self.position = "Hold"
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = None
        self.open_deal_price = None
        self.leverage = 1  # Default leverage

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

    def trade(self, open_price, high_price, low_price, trade_volume, leverage):
        # Calculate the available balance (total balance minus the margin)
        available_balance = self.balance - abs(self.margin)

        # If the trader decides to open a position in the opposite direction, close the current position first
        if (trade_volume < 0 and self.position == "Long") or (trade_volume > 0 and self.position == "Short"):
            self.close_position(open_price)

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
            "self.status": self.status
        }

# Test
trader = MarginTrade(balance=1000)
print(trader.trade(100, 105, 95, 0.5, 10))
print(trader.trade(102, 108, 97, 0.5, 5)) # Increase the long position
print(trader.trade(104, 108, 97, -0.5, 5))  # Change to short position
print(trader.trade(97, 98, 90, 0, 5))

