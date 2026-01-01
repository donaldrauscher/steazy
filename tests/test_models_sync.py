import yaml
import pytest
from steazy.config import INGREDIENTS_PATH
from steazy.models import Ingredient, Flavor

def test_enums_match_yaml():
    # Load YAML data
    with open(INGREDIENTS_PATH, 'r') as f:
        data = yaml.safe_load(f)
    
    yaml_ingredients = data.get('ingredients', {})
    
    # 1. Check Ingredient (Enum) <-> YAML keys
    yaml_keys = set(yaml_ingredients.keys())
    enum_keys = set(item.value for item in Ingredient)
    
    # Assert every YAML key is in Enum
    missing_in_enum = yaml_keys - enum_keys
    assert not missing_in_enum, f"Keys in YAML but not in Ingredient Enum: {missing_in_enum}"
    
    # Assert every Enum key is in YAML
    missing_in_yaml = enum_keys - yaml_keys
    assert not missing_in_yaml, f"Keys in Ingredient Enum but not in YAML: {missing_in_yaml}"
    
    # 2. Check Flavor (Enum) <-> YAML flavors
    yaml_flavors = set()
    for ing_data in yaml_ingredients.values():
        flavors = ing_data.get('flavors', [])
        if flavors:
            yaml_flavors.update(flavors)
            
    enum_flavors = set(item.value for item in Flavor)
    
    # Assert every YAML flavor is in Enum
    missing_flavors_in_enum = yaml_flavors - enum_flavors
    assert not missing_flavors_in_enum, f"Flavors in YAML but not in Flavor Enum: {missing_flavors_in_enum}"
    
    # Assert every Enum flavor is in YAML
    missing_flavors_in_yaml = enum_flavors - yaml_flavors
    assert not missing_flavors_in_yaml, f"Flavors in Flavor Enum but not used in YAML: {missing_flavors_in_yaml}"
