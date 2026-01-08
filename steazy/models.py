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
    COCCHI_AMERICANO = "cocchi_americano"
    KINA_LILLET = "kina_lillet"
    DRY_SHERRY = "dry_sherry"
    MARSALA = "marsala"

    # --- Liqueurs & Amari ---
    CAMPARI = "campari"
    APEROL = "aperol"
    SELECT = "select"
    CAPPELLETTI = "cappelletti"
    GRAN_CLASSICO = "gran_classico"

    AMARO_NONINO = "amaro_nonino"
    MONTENEGRO = "montenegro"
    AMARO_LUCANO = "amaro_lucano"
    AMARO_MELETTI = "amaro_meletti"

    AVERNA = "averna"
    RAMAZZOTTI = "ramazzotti"
    CYNAR = "cynar"
    BRAULIO = "braulio"

    FERNET = "fernet"
    FERNET_BRANCA = "fernet_branca"
    BRANCA_MENTA = "branca_menta"
    GENEPY = "genepy"

    AMARETTO = "amaretto"
    CHERRY_LIQUEUR = "cherry_liqueur"
    COINTREAU = "cointreau"
    DRY_CURACAO = "dry_curacao"
    TRIPLE_SEC = "triple_sec"
    GRAND_MARNIER = "grand_marnier"
    COFFEE_LIQUEUR = "coffee_liqueur"
    CHARTREUSE_GREEN = "chartreuse_green"
    CHARTREUSE_YELLOW = "chartreuse_yellow"
    BENEDICTINE = "benedictine"
    ELDERFLOWER_LIQUEUR = "elderflower_liqueur"
    MARASCHINO = "maraschino"
    CREAM_LIQUEUR = "cream_liqueur"
    SUZE = "suze"
    ABSINTHE = "absinthe"

    # --- Syrups & Sweeteners ---
    SIMPLE_SYRUP = "simple_syrup"
    DEMERARA_SYRUP = "demerara_syrup"
    HONEY = "honey"
    HONEY_SYRUP = "honey_syrup"
    MAPLE_SYRUP = "maple_syrup"
    ORGEAT = "orgeat"
    GRENADINE = "grenadine"
    GINGER_SYRUP = "ginger_syrup"

    # --- Citrus & Fruit Juice ---
    LEMON_JUICE = "lemon_juice"
    LIME_JUICE = "lime_juice"
    ORANGE_JUICE = "orange_juice"
    GRAPEFRUIT_JUICE = "grapefruit_juice"
    PINEAPPLE_JUICE = "pineapple_juice"
    CRANBERRY_JUICE = "cranberry_juice"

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

# --- Extraction Models ---

class RecipeIngredientExtract(BaseModel):
    ingredient: str = Field(description="The original text name of the ingredient")
    quantity: Optional[Union[str, float]] = Field(default=None, description="The numeric amount (e.g., 2, 1.5) or fraction string (e.g., '1/2'). For garnishes like 'cherry' or 'twist' without a specified quantity, default to 1. For dashes, this should be the number of dashes.")
    unit: Optional[str] = Field(default=None, description="The unit of measurement (e.g., 'oz', 'dash', 'tsp'). Use 'garnish' for items like cherries or twists if no other unit applies. If the original text is '2 dashes', quantity is 2 and unit is 'dash'.")
    optional: bool = Field(default=False, description="Whether this ingredient is optional (e.g., 'optional egg white')")

class RecipeExtract(BaseModel):
    name: str = Field(description="The name of the cocktail")
    ingredients: List[RecipeIngredientExtract] = Field(description="List of ingredients in the cocktail")
    prep: str = Field(description="The preparation instructions")

class RecipeListExtract(BaseModel):
    recipes: List[RecipeExtract] = Field(description="List of extracted cocktail recipes")

# --- Enriched Models ---

class RecipeIngredient(RecipeIngredientExtract):
    ingredient_matches: Optional[List[Ingredient]] = Field(
        default=None,
        description="Ingredients to which the original ingredient could map, list all valid options here.",
    )

class Recipe(RecipeExtract):
    ingredients: List[RecipeIngredient] = Field(description="List of ingredients in the cocktail")
    tags: Optional[List[str]] = Field(default_factory=list, description="Tags for filtering, e.g. 'steazy'")
    flavors: Optional[List[Flavor]] = Field(default_factory=list, description="Canonical flavor profile tags for the cocktail")
    alcohol_score: Optional[float] = Field(default=None, description="Estimated alcohol score based on volume and ingredients.")

class RecipeList(BaseModel):
    recipes: List[Recipe] = Field(description="List of extracted cocktail recipes")

# --- Helper Models (Enrichment Logic) ---

class IngredientMatch(BaseModel):
    matches: Dict[str, Optional[List[Ingredient]]] = Field(
        description="A dictionary mapping the original ingredient name to a list of canonical keys from the aliases list. If no match is found, the value should be null."
    )

class FinalFlavorProfile(BaseModel):
    tags: List[Flavor] = Field(description="The final list of flavor tags for the cocktail.")


class BarInventory(BaseModel):
    ingredients: List[Ingredient] = Field(default_factory=list, description="List of ingredients currently in the bar")

# --- Remix Models ---

class RemixTargetProfile(BaseModel):
    flavor_tags: Optional[List[str]] = Field(None, description="Desired flavor profiles (e.g. ['spicy', 'citrus'])")
    structure_tags: Optional[List[str]] = Field(None, description="Desired structure profiles (e.g. ['spirit_forward'])")

class RemixConstraints(BaseModel):
    avoid_ingredients: Optional[List[str]] = Field(None, description="Ingredients to avoid")
    require_ingredients: Optional[List[str]] = Field(None, description="Ingredients to include")
    max_alcohol_score: Optional[float] = Field(None, description="Maximum alcohol score")
    bar_inventory: Optional[List[str]] = Field(None, description="Available inventory if strictly enforced")

class RemixedRecipe(Recipe):
    explanation: str = Field(description="Explanation of why changes were made, detailing substitutions and balance adjustments.")
