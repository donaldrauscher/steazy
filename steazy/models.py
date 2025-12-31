from typing import List, Optional, Union, Dict
from pydantic import BaseModel, Field

class Ingredient(BaseModel):
    item: str = Field(description="The name of the ingredient")
    quantity: Optional[Union[str, float]] = Field(default=None, description="The numeric amount (e.g., 2, 1.5) or fraction string (e.g., '1/2'). For garnishes like 'cherry' or 'twist' without a specified quantity, default to 1. For dashes, this should be the number of dashes.")
    unit: Optional[str] = Field(default=None, description="The unit of measurement (e.g., 'oz', 'dash', 'tsp'). Use 'garnish' for items like cherries or twists if no other unit applies. If the original text is '2 dashes', quantity is 2 and unit is 'dash'.")

class RecipeBase(BaseModel):
    name: str = Field(description="The name of the cocktail")
    ingredients: List[Ingredient] = Field(description="List of ingredients in the cocktail")
    prep: str = Field(description="The preparation instructions")

class Recipe(RecipeBase):
    tags: Optional[List[str]] = Field(default_factory=list, description="Tags for filtering, e.g. 'steazy'")
    flavors: Optional[List[str]] = Field(default_factory=list, description="Flavor profile tags for the cocktail")

class RecipeBaseList(BaseModel):
    recipes: List[RecipeBase] = Field(description="List of extracted cocktail recipes")

class RecipeList(BaseModel):
    recipes: List[Recipe] = Field(description="List of extracted cocktail recipes")

class IngredientMatch(BaseModel):
    matches: Dict[str, Optional[str]] = Field(
        description="A dictionary mapping the original ingredient name to the canonical key from the aliases list. If no match is found, the value should be null."
    )

class FinalFlavorProfile(BaseModel):
    tags: List[str] = Field(description="The final list of flavor tags for the cocktail.")
