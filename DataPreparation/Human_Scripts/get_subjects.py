import requests
from bs4 import BeautifulSoup
import json


def get_all_arxiv_categories():
    """
    Scrape all available arXiv categories from the taxonomy page.
    Returns a dictionary with category codes as keys and descriptions as values.
    """
    url = "https://arxiv.org/category_taxonomy"
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        categories = {}
        
        # Find all category entries
        # The taxonomy page has <h4> tags with category codes
        for h4 in soup.find_all('h4'):
            # Category code is in the format "cs.AI (Artificial Intelligence)"
            text = h4.get_text(strip=True)
            
            # Extract category code and description
            if '(' in text and ')' in text:
                parts = text.split('(')
                code = parts[0].strip()
                description = parts[1].rstrip(')')
                categories[code] = description
        
        print(f"✅ Found {len(categories)} categories")
        return categories
    
    except Exception as e:
        print(f"❌ Error fetching categories: {e}")
        return None


def save_categories_to_file(filename="arxiv_categories.json"):
    """Fetch and save all categories to a JSON file."""
    categories = get_all_arxiv_categories()
    
    if categories:
        with open(filename, 'w') as f:
            json.dump(categories, f, indent=2)
        print(f"💾 Saved {len(categories)} categories to {filename}")
        return categories
    return None


def get_categories_by_field(field_prefix):
    """
    Get all categories for a specific field.
    
    Args:
        field_prefix: Field prefix like 'cs', 'math', 'physics', 'stat', etc.
    
    Returns:
        Dictionary of categories matching the prefix
    """
    all_categories = get_all_arxiv_categories()
    
    if not all_categories:
        return None
    
    # Filter categories by prefix
    field_categories = {
        code: desc for code, desc in all_categories.items() 
        if code.startswith(field_prefix + '.')
    }
    
    print(f"\n📚 {field_prefix.upper()} Categories ({len(field_categories)}):")
    for code, desc in sorted(field_categories.items()):
        print(f"  {code}: {desc}")
    
    return field_categories


def print_all_categories_grouped():
    """Print all categories grouped by field."""
    categories = get_all_arxiv_categories()
    
    if not categories:
        return
    
    # Group by field prefix
    fields = {}
    for code, desc in categories.items():
        if '.' in code:
            prefix = code.split('.')[0]
        else:
            prefix = code
        
        if prefix not in fields:
            fields[prefix] = []
        fields[prefix].append((code, desc))
    
    # Print grouped
    print("\n" + "="*70)
    print("ALL ARXIV CATEGORIES BY FIELD")
    print("="*70)
    
    for field, cats in sorted(fields.items()):
        print(f"\n{field.upper()} ({len(cats)} categories):")
        for code, desc in sorted(cats):
            print(f"  {code:<20} {desc}")


# Example usage
if __name__ == "__main__":
    # Option 1: Get all categories
    print("Fetching all arXiv categories...\n")
    all_cats = get_all_arxiv_categories()
    
    if all_cats:
        print(f"\nTotal categories: {len(all_cats)}")
        
        # Show first 10 as example
        print("\nFirst 10 categories:")
        for code, desc in list(all_cats.items())[:10]:
            print(f"  {code}: {desc}")
    
    print("\n" + "-"*70)
    get_categories_by_field('cs')  # Computer Science
    get_categories_by_field('math')  # Mathematics
    get_categories_by_field('physics')  # Physics
    get_categories_by_field('stat')  # Statistics
    
    print("\n" + "-"*70)
    save_categories_to_file()
    
    print_all_categories_grouped()