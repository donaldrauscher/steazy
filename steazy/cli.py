import uuid
import click
import os
from steazy.agent import chat_with_agent
from steazy.recipes.extract import extract_recipes
from steazy.recipes.enrich import process_library_enrichment, process_library_clear_enrichment
from steazy.config import RAW_DATA_DIR

@click.group()
def cli():
    """Steazy - Your AI Cocktail Assistant"""
    pass

@cli.command()
@click.argument('message', required=False)
def chat(message):
    """Chat with Steazy about cocktails.
    
    If MESSAGE is provided, sends a single message.
    Otherwise, starts an interactive session.
    """
    if message:
        # For single message, we can use a fresh thread or default
        thread_id = str(uuid.uuid4())
        response = chat_with_agent(message, thread_id=thread_id)
        click.echo(response)
    else:
        # For interactive session, use a persistent thread_id
        thread_id = str(uuid.uuid4())
        click.echo("Starting interactive chat session with Steazy. Type 'exit' or 'quit' to end.")
        while True:
            try:
                user_input = click.prompt(click.style("You", fg="green"), type=str)
                if user_input.lower() in ['exit', 'quit']:
                    click.echo("Goodbye!")
                    break
                response = chat_with_agent(user_input, thread_id=thread_id)
                click.echo(click.style("Steazy: ", fg="magenta") + response)
            except (KeyboardInterrupt, EOFError):
                click.echo("\nGoodbye!")
                break

@cli.group()
def recipes():
    """Manage the cocktail recipes."""
    pass

@recipes.command()
@click.argument('path', required=False)
def extract(path):
    """Extract cocktail recipes from a DOCX file.
    
    PATH is the path to the cocktail recipes document. 
    Defaults to 'Cocktail Recipes.docx' in the raw data directory.
    """
    if not path:
        path = str(RAW_DATA_DIR / 'Cocktail Recipes.docx')
    
    extract_recipes(path)

@recipes.command()
@click.argument('name', required=False)
def enrich(name):
    """Enrich the recipes with flavor tags.
    
    NAME is the optional name of a specific cocktail recipe to enrich.
    If not provided, all recipes will be enriched.
    """
    process_library_enrichment(name)

@recipes.command(name="enrich-rm")
@click.argument('name', required=False)
@click.option('--dry-run', is_flag=True, default=False, help="Show what would change without writing files.")
def clear_enrichment(name, dry_run):
    """Remove enrichment fields from recipes (ingredient matches + flavors).

    NAME is the optional name of a specific cocktail recipe to clear.
    If not provided, all recipes will be cleared.
    """
    changed, considered = process_library_clear_enrichment(name, dry_run=dry_run)
    if dry_run:
        click.echo(f"[dry-run] Would clear enrichment for {changed}/{considered} recipe file(s).")
    else:
        click.echo(f"Cleared enrichment for {changed}/{considered} recipe file(s).")

if __name__ == '__main__':
    cli()
