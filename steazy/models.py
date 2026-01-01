from typing import List, Optional, Union, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field, model_validator

class Ingredient(str, Enum):
    # --- Base Spirits ---
    GIN = "gin"
    VODKA = "vodka"
    WHITE_RUM = "white_rum"
    AGED_RUM = "aged_rum"
    BOURBON = "bourbon"
    RYE = "rye"
    WHISKEY = "whiskey"
    SCOTCH = "scotch"
    IRISH_WHISKEY = "irish_whiskey"
    JAPANESE_WHISKY = "japanese_whisky"
    BRANDY_COGNAC = "brandy_cognac"
    MEZCAL = "mezcal"
    TEQUILA_BLANCO = "tequila_blanco"
    TEQUILA_REPOSADO = "tequila_reposado"
    TEQUILA_ANEJO = "tequila_anejo"

    # --- Fortified & Aromatized Wines ---
    DRY_VERMOUTH = "dry_vermouth"
    SWEET_VERMOUTH = "sweet_vermouth"
    BIANCO_VERMOUTH = "bianco_vermouth"
    LILLET = "lillet"
    AROMATIZED_WINE_BITTER = "aromatized_wine_bitter"
    DRY_SHERRY = "dry_sherry"
    MARSALA = "marsala"

    # --- Liqueurs & Amari ---
    ORANGE_APERITIVO = "orange_aperitivo"
    AMARO_LIGHT = "amaro_light"
    AMARO_DARK = "amaro_dark"
    AMARO_ALPINE = "amaro_alpine"
    AMARETTO = "amaretto"
    CHERRY_LIQUEUR = "cherry_liqueur"
    ORANGE_LIQUEUR = "orange_liqueur"
    COFFEE_LIQUEUR = "coffee_liqueur"
    HERBAL_LIQUEUR = "herbal_liqueur"
    MARASCHINO = "maraschino"
    CREAM_LIQUEUR = "cream_liqueur"
    SUZE = "suze"
    ABSINTHE = "absinthe"

    # --- Syrups & Sweeteners ---
    SIMPLE_SYRUP = "simple_syrup"
    DEMERARA_SYRUP = "demerara_syrup"
    HONEY = "honey"
    MAPLE_SYRUP = "maple_syrup"
    ORGEAT = "orgeat"
    GRENADINE = "grenadine"
    GINGER_SYRUP = "ginger_syrup"

    # --- Citrus & Fruit Juice ---
    CITRUS_LEMON = "citrus_lemon"
    CITRUS_LIME = "citrus_lime"
    CITRUS_ORANGE = "citrus_orange"
    GRAPEFRUIT = "grapefruit"
    PINEAPPLE = "pineapple"
    BERRY = "berry"

    # --- Bitters & Modifiers ---
    AROMATIC_BITTERS = "aromatic_bitters"
    ORANGE_BITTERS = "orange_bitters"
    PEYCHAUDS_BITTERS = "peychauds_bitters"
    ORANGE_FLOWER_WATER = "orange_flower_water"
    SALINE = "saline"
    OLIVE_BRINE = "olive_brine"

    # --- Mixers & Pantry ---
    EGG_WHITE = "egg_white"
    CREAM = "cream"
    SODA = "soda"
    TONIC = "tonic"
    GINGER_BEER = "ginger_beer"
    WATER = "water"

    # --- Wine ---
    RED_WINE = "red_wine"
    SPARKLING_WINE = "sparkling_wine"

    # --- Garnishes ---
    OLIVE_GARNISH = "olive_garnish"
    LEMON_GARNISH = "lemon_garnish"
    LIME_GARNISH = "lime_garnish"
    ORANGE_GARNISH = "orange_garnish"
    MINT = "mint"
    BASIL = "basil"
    CHERRY_GARNISH = "cherry_garnish"
    CUCUMBER = "cucumber"

class Flavor(str, Enum):
    # --- Layer A: Core taste ---
    SWEET = "sweet"
    BITTER = "bitter"
    SOUR = "sour"
    SALTY = "salty"
    UMAMI = "umami"

    # --- Layer B: Flavor character ---
    
    # Citrus & fruit
    CITRUS = "citrus"
    ORANGE = "orange"
    LEMON = "lemon"
    LIME = "lime"
    GRAPEFRUIT = "grapefruit"
    STONE_FRUIT = "stone_fruit"
    BERRY = "berry"
    APPLE_PEAR = "apple_pear"
    TROPICAL = "tropical"
    FRUITY = "fruity"

    # Herbal / botanical
    HERBAL = "herbal"
    FLORAL = "floral"
    BOTANICAL = "botanical"
    PINEY = "piney"
    MINTY = "minty"
    VEGETAL = "vegetal"
    ANISE = "anise"
    LICORICE = "licorice"

    # Spice & warmth
    SPICY = "spicy"
    PEPPERY = "peppery"
    BAKING_SPICE = "baking_spice"
    GINGER = "ginger"
    CINNAMON_CLOVE = "cinnamon_clove"
    OAK = "oak"

    # Bittering agents
    AMARO = "amaro"
    APERITIVO = "aperitivo"
    QUININE = "quinine"
    GENTIAN = "gentian"

    # Sweetness type
    CARAMEL = "caramel"
    VANILLA = "vanilla"
    HONEY = "honey"
    MOLASSES = "molasses"
    CHOCOLATE = "chocolate"
    NUTTY = "nutty"
    COFFEE = "coffee"
    MALTY = "malty"

    # Earth / smoke / funk
    EARTHY = "earthy"
    SMOKY = "smoky"
    FUNKY = "funky"
    SAVORY = "savory"

    # --- Layer C: Structure & feel ---
    SPIRIT_FORWARD = "spirit_forward"
    REFRESHING = "refreshing"
    BRIGHT = "bright"
    RICH = "rich"
    DRY = "dry"
    ROUND = "round"
    
    # Additional Structure/Feel
    CREAMY = "creamy"
    LIGHT = "light"
    CLEAN = "clean"
    NEUTRAL = "neutral"
    COMPLEX = "complex"
    LIGHTLY_SWEET = "lightly_sweet"

# --- Extract Models (Ingestion) ---

class RecipeIngredientExtract(BaseModel):
    ingredient: str = Field(description="The original text name of the ingredient")
    quantity: Optional[Union[str, float]] = Field(default=None, description="The numeric amount (e.g., 2, 1.5) or fraction string (e.g., '1/2'). For garnishes like 'cherry' or 'twist' without a specified quantity, default to 1. For dashes, this should be the number of dashes.")
    unit: Optional[str] = Field(default=None, description="The unit of measurement (e.g., 'oz', 'dash', 'tsp'). Use 'garnish' for items like cherries or twists if no other unit applies. If the original text is '2 dashes', quantity is 2 and unit is 'dash'.")

    @model_validator(mode='before')
    @classmethod
    def migrate_legacy_item(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if 'item' in data and 'ingredient' not in data and 'item_raw' not in data:
                 data['ingredient'] = data['item']
            elif 'item_raw' in data and 'ingredient' not in data:
                data['ingredient'] = data['item_raw']
        return data

class RecipeExtract(BaseModel):
    name: str = Field(description="The name of the cocktail")
    ingredients: List[RecipeIngredientExtract] = Field(description="List of ingredients in the cocktail")
    prep: str = Field(description="The preparation instructions")

class RecipeListExtract(BaseModel):
    recipes: List[RecipeExtract] = Field(description="List of extracted cocktail recipes")

# --- Full Models (Enriched) ---

class RecipeIngredient(RecipeIngredientExtract):
    ingredient_matches: Optional[List[Ingredient]] = Field(
        default=None,
        description="If the ingredient could map to multiple canonical keys (e.g. 'A or B' or a generic like 'whiskey'), list all valid options here.",
    )

    @model_validator(mode='before')
    @classmethod
    def migrate_legacy_item(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # If a previous run accidentally stored a list in ingredient_match, normalize it.
            # We keep ingredient_match as a single (primary) value and store the full list in ingredient_matches.
            if isinstance(data.get('ingredient_match'), list) and 'ingredient_matches' not in data:
                data['ingredient_matches'] = data['ingredient_match']

            if 'item' in data and 'ingredient' not in data and 'item_raw' not in data:
                 data['ingredient'] = data['item']
            elif 'item_raw' in data:
                if 'ingredient' not in data:
                    data['ingredient'] = data['item_raw']

            # If we have a single match but no list, populate the list for consistency.
            # Also handle legacy string in ingredient_match if it exists
            legacy_match = data.get('ingredient_match')
            if legacy_match and not isinstance(legacy_match, list) and not data.get('ingredient_matches'):
                data['ingredient_matches'] = [legacy_match]
            
            # Remove legacy field to avoid validation errors if we want to be strict,
            # but mainly so it doesn't propagate if we dump this model back to dict
            if 'ingredient_match' in data:
                del data['ingredient_match']
                
        return data

class Recipe(RecipeExtract):
    ingredients: List[RecipeIngredient] = Field(description="List of ingredients in the cocktail")
    tags: Optional[List[str]] = Field(default_factory=list, description="Tags for filtering, e.g. 'steazy'")
    flavors: Optional[List[Flavor]] = Field(default_factory=list, description="Canonical flavor profile tags for the cocktail")

class RecipeList(BaseModel):
    recipes: List[Recipe] = Field(description="List of extracted cocktail recipes")

# --- Helper Models (Enrichment Logic) ---

class IngredientMatch(BaseModel):
    matches: Dict[str, Optional[List[Ingredient]]] = Field(
        description="A dictionary mapping the original ingredient name to a list of canonical keys from the aliases list. If no match is found, the value should be null."
    )

class FinalFlavorProfile(BaseModel):
    tags: List[Flavor] = Field(description="The final list of flavor tags for the cocktail.")
