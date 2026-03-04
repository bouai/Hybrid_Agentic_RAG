from langchain_core.tools import tool

@tool
def calculate_yoy_growth(current_year_value: float, previous_year_value: float) -> str:
    """
    Calculates the Year-over-Year (YoY) growth percentage.
    """

    if previous_year_value == 0:
        return "Cannot calculate YoY growth: Previous year value is 0."
    
    growth = ((current_year_value - previous_year_value) / previous_year_value) * 100

    return f"The Year-over-Year growth is {growth:.2f}%"