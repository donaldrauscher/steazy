import os
import yaml
import re
from docx import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from steazy.llm import get_llm
from steazy.models import Recipe, RecipeList, RecipeListExtract, RecipeIngredient
from steazy.config import RECIPES_DIR
from steazy.utils import normalize_recipe_fractions, to_float

def extract_text_from_docx(file_path):
    doc = Document(file_path)
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text.strip())
    return '\n'.join(full_text)

def save_recipe_to_yaml(recipe: Recipe, output_dir=RECIPES_DIR):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Convert Pydantic model to dict
    recipe_dict = recipe.model_dump(mode='json')
    
    # Clean up fractions
    recipe_dict = normalize_recipe_fractions(recipe_dict)
    
    # Ensure quantities are floats
    if 'ingredients' in recipe_dict:
        for ing in recipe_dict['ingredients']:
            if 'quantity' in ing:
                ing['quantity'] = to_float(ing['quantity'])
    
    # Sanitize filename
    safe_name = re.sub(r'[^a-zA-Z0-9_\-]', '_', recipe_dict['name'].lower()).strip('_')
    safe_name = re.sub(r'_{2,}', '_', safe_name)
    filename = os.path.join(output_dir, f"{safe_name}.yaml")
    
    with open(filename, 'w') as f:
        yaml.dump(recipe_dict, f, sort_keys=False, allow_unicode=True)
    print(f"Saved {recipe_dict['name']} to {filename}")

def create_extraction_chain(llm):
    """
    Creates an extraction chain that uses .with_structured_output if available,
    otherwise falls back to PydanticOutputParser with partialed instructions.
    """
    # Updated prompt instructions to be more explicit about garnishes, dashes, and optional ingredients
    system_prompt = """You are a data extraction assistant. Extract cocktail recipes from the provided text into the requested JSON format.
    
    CRITICAL: Only extract recipes where the name is explicitly present in the text. If you find a recipe fragment without a title/name, DO NOT extract it and DO NOT invent a name.

    Pay special attention to ingredient quantities and units:
    - For garnishes (like "cherry", "twist", "olive") that don't have a specific quantity, set quantity to "1" and unit to "garnish".
    - For ingredients measured in "dashes" (e.g. "2 dashes bitters"), set quantity to the number (2) and unit to "dash".
    - Ensure all fractions are preserved as strings or converted to decimals.
    - Check if an ingredient is marked as optional (e.g. "optional egg white", "egg white (optional)") and set the 'optional' field to true.
    
    {format_instructions}
    """

    try:
        # Check if we can inject system instructions into with_structured_output
        structured_llm = llm.with_structured_output(RecipeListExtract)
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt.replace("{format_instructions}", "")), 
            ("human", "{text}")
        ])
        chain = prompt | structured_llm
        return chain
    except Exception:
        # Fallback to standard parser
        parser = PydanticOutputParser(pydantic_object=RecipeListExtract)
        # Inject format instructions directly into the prompt via partial
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}")
        ]).partial(format_instructions=parser.get_format_instructions())
        
        chain = prompt | llm | parser
        return chain

def process_chain_result(result):
    """
    Normalizes the output from the extraction chain into a list of Recipe objects.
    We need to manually promote RecipeIngredientExtract to RecipeIngredient.
    """
    recipes = []
    
    # Extract list of RecipeExtract objects
    if isinstance(result, RecipeListExtract):
        base_recipes = result.recipes
    elif isinstance(result, RecipeList):
        # Should not happen with RecipeListExtract but for safety
        base_recipes = result.recipes 
    elif isinstance(result, dict) and 'recipes' in result:
        # If dict, we might need to cast to RecipeExtract first or process manually
         # Let's assume it matches RecipeExtract structure
         from steazy.models import RecipeExtract
         base_recipes = [RecipeExtract(**r) for r in result['recipes']]
    elif isinstance(result, list):
         from steazy.models import RecipeExtract
         base_recipes = [RecipeExtract(**r) for r in result]
    else:
        raise ValueError(f"Unexpected result type: {type(result)}")
    
    for base in base_recipes:
        # Convert RecipeIngredientExtract to RecipeIngredient
        # RecipeIngredient inherits from RecipeIngredientExtract so we can just dump and load
        ingredients = []
        for ing in base.ingredients:
            # We create RecipeIngredient from RecipeIngredientExtract data
            ingredients.append(RecipeIngredient(**ing.model_dump()))
            
        # Create full Recipe object
        recipe = Recipe(
            name=base.name,
            prep=base.prep,
            ingredients=ingredients
        )
        recipes.append(recipe)
        
    return recipes

def extract_recipes(docx_path):
    if not os.path.exists(docx_path):
        print(f"Error: {docx_path} not found.")
        return

    print("Reading document...")
    try:
        text = extract_text_from_docx(docx_path)
    except Exception as e:
        print(f"Error reading docx file: {e}")
        return
        
    if not text:
        print("No text found in document.")
        return

    print("Extracting recipes with AI (this may take a moment)...")
    
    # Use RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=6000,
        chunk_overlap=1000,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    
    print(f"Split document into {len(chunks)} chunks.")
    
    # Setup LCEL chain
    llm = get_llm()
    
    chain = create_extraction_chain(llm)

    all_recipes = {} # Use dict for deduplication by name
    
    try:
        for i, chunk in enumerate(chunks):
            print(f"Processing chunk {i+1}/{len(chunks)}...")
            try:
                # Invoke the chain
                result = chain.invoke({"text": chunk})

                try:
                    recipes = process_chain_result(result)
                except ValueError as e:
                    print(f"Skipping chunk {i+1}: {e}")
                    continue

                print(f"Found {len(recipes)} recipes in chunk {i+1}.")
                
                for recipe in recipes:
                    if not recipe.name:
                        continue

                    # Filter out generic/placeholder names often generated from partial chunks
                    bad_names = ["unnamed", "unamed", "unknown", "untitled", "cocktail recipe"]
                    if any(bad in recipe.name.lower() for bad in bad_names):
                        print(f"Skipping likely partial recipe with placeholder name: {recipe.name}")
                        continue

                    if recipe.name:
                        # Auto-tag custom recipes
                        name_lower = recipe.name.lower()
                        if any(keyword in name_lower for keyword in ["steve's version", "steve version", "steazy"]):
                            if "steazy" not in recipe.tags:
                                recipe.tags.append("steazy")

                    # Simple deduplication by name
                    if recipe.name:
                        all_recipes[recipe.name] = recipe
            except Exception as e:
                print(f"Error parsing chunk {i+1}: {e}")
                # Continue to next chunk even if one fails
        
        print(f"Total unique recipes found: {len(all_recipes)}")
        
        for recipe in all_recipes.values():
            save_recipe_to_yaml(recipe)
            
        print("Done!")
    except Exception as e:
        print(f"Error parsing recipes: {e}")
        import traceback
        traceback.print_exc()
