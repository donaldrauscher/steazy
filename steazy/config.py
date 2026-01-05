from pathlib import Path

# Project root is one level up from this package
# If steazy is installed as a package, we might need a different strategy, 
# but for this structure: /project_root/steazy/config.py
PACKAGE_ROOT = Path(__file__).parent
PROJECT_ROOT = PACKAGE_ROOT.parent

# Data Directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RECIPES_DIR = DATA_DIR / "recipes"
BAR_DIR = DATA_DIR / "bar"
INVENTORY_PATH = BAR_DIR / "inventory.yaml"

# Resources (inside the package)
RESOURCES_DIR = PACKAGE_ROOT / "resources"
INGREDIENTS_PATH = RESOURCES_DIR / "ingredients.yaml"

# Ensure directories exist
RECIPES_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
BAR_DIR.mkdir(parents=True, exist_ok=True)

# LLM Configuration
LLM_MODEL_NAME = "gemini-3-flash-preview"
