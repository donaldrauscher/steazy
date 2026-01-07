import pytest
import pandas as pd
from unittest.mock import MagicMock
from steazy.tools.analysis import recommend_ingredients
from steazy.models import BarInventory, Ingredient

@pytest.fixture
def mock_runtime():
    runtime = MagicMock()
    # Inventory has only GIN
    runtime.state = {
        "bar_inventory": BarInventory(ingredients=[Ingredient.GIN])
    }
    return runtime

def test_recommend_ingredients(mock_runtime, monkeypatch):
    # Mock dataframe
    data = [
        # Recipe A: Gin (Have), Lemon (Missing)
        {"recipe_name": "Recipe A", "ingredient": "Gin", "optional": False, "canonical_matches": ["gin"]},
        {"recipe_name": "Recipe A", "ingredient": "Lemon", "optional": False, "canonical_matches": ["lemon_juice"]},
        
        # Recipe B: Gin (Have), Lemon (Missing)
        {"recipe_name": "Recipe B", "ingredient": "Gin", "optional": False, "canonical_matches": ["gin"]},
        {"recipe_name": "Recipe B", "ingredient": "Lemon", "optional": False, "canonical_matches": ["lemon_juice"]},
        
        # Recipe C: Lime (Missing)
        {"recipe_name": "Recipe C", "ingredient": "Lime", "optional": False, "canonical_matches": ["lime_juice"]},
    ]
    mock_df = pd.DataFrame(data)
    
    monkeypatch.setattr('steazy.tools.analysis.load_recipes_dataframe', lambda: mock_df)
    
    result = recommend_ingredients.func(mock_runtime, top_n=5)
    
    print(result)
    
    # Should contain Lemon Juice with count 2
    assert "lemon_juice" in result
    assert "2" in result
    
    # Should contain Lime Juice with count 1
    assert "lime_juice" in result
    assert "1" in result

def test_recommend_ingredients_multiple_matches(mock_runtime, monkeypatch):
    # Test recipe with multiple matches for one ingredient (e.g. Bourbon OR Rye)
    data = [
        # Whiskey Sour: Whiskey (Missing -> Bourbon, Rye)
        {"recipe_name": "Whiskey Sour", "ingredient": "Whiskey", "optional": False, "canonical_matches": ["bourbon", "rye"]},
    ]
    mock_df = pd.DataFrame(data)
    
    monkeypatch.setattr('steazy.tools.analysis.load_recipes_dataframe', lambda: mock_df)
    
    result = recommend_ingredients.func(mock_runtime, top_n=5)
    
    print(result)
    
    assert "bourbon" in result
    assert "rye" in result
    assert "1" in result # Each appears once
