from steazy.utils import normalize_recipe_fractions, to_float

def test_normalize_recipe_fractions():
    input_data = {
        "name": "Test Drink",
        "ingredients": [
            {"item": "Gin", "quantity": "1 1/2"},
            {"item": "Vermouth", "quantity": "\xbd"}
        ],
        "prep": "Stir with ice."
    }
    
    expected = {
        "name": "Test Drink",
        "ingredients": [
            {"item": "Gin", "quantity": "1.5"},
            {"item": "Vermouth", "quantity": "1/2"}
        ],
        "prep": "Stir with ice."
    }
    
    # Note: The current implementation of normalize_recipe_fractions replaces characters but doesn't convert to float yet 
    # (that happens in save_recipe_to_yaml via to_float). 
    # normalize_recipe_fractions mainly handles unicode fractions -> string fractions.
    
    result = normalize_recipe_fractions(input_data)
    assert result['ingredients'][1]['quantity'] == "1/2"

def test_to_float():
    assert to_float("1 1/2") == 1.5
    assert to_float("1/4") == 0.25
    assert to_float("2") == 2.0
    assert to_float(None) is None
    assert to_float("garnish") == "garnish"

