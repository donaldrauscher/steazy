import yaml

from steazy.recipes.enrich import process_library_clear_enrichment


def test_process_library_clear_enrichment_removes_fields(tmp_path):
    recipes_dir = tmp_path / "recipes"
    recipes_dir.mkdir(parents=True, exist_ok=True)

    recipe_path = recipes_dir / "test.yaml"
    recipe_path.write_text(
        yaml.dump(
            {
                "name": "Turf Club",
                "ingredients": [
                    {
                        "ingredient": "Lemon twist or olive",
                        "quantity": 1,
                        "unit": "garnish",
                        "ingredient_match": "lemon_garnish",
                        "ingredient_matches": ["lemon_garnish", "olive_garnish"],
                    }
                ],
                "prep": "Do the thing.",
                "flavors": ["citrus", "bright"],
                "tags": [],
            },
            sort_keys=False,
            allow_unicode=True,
        )
    )

    changed, considered = process_library_clear_enrichment(recipes_dir=recipes_dir)
    assert considered == 1
    assert changed == 1

    data = yaml.safe_load(recipe_path.read_text())
    assert "flavors" not in data
    assert "ingredient_match" not in data["ingredients"][0]
    assert "ingredient_matches" not in data["ingredients"][0]


