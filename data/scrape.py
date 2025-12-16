import os
import json
import re
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from datetime import datetime
import time

# --- Configuration ---
BOOK_TITLE = "Open WA Weather and Climate Book"
BASE_URL = "https://openwa.pressbooks.pub/weatherandclimate/"
CORPUS_DIR = "OpenWABook"  # Saves files to this folder
METADATA_FILE = "metadata.json"
# ---------------------

def get_subsection_links():
    """
    Fetches the main table of contents and scrapes all links
    to the content subsections (chapters).
    """
    print(f"Fetching table of contents from {BASE_URL}...")
    try:
        response = requests.get(BASE_URL, timeout=30)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Error fetching TOC: {e}")
        return []

    soup = BeautifulSoup(response.text, 'html.parser')
    
    links = []
    
    # Pressbooks typically uses different selectors for chapter links
    # Try multiple strategies to find chapter links
    
    # Strategy 1: Find all links in the main content that point to /chapter/ URLs
    all_links = soup.find_all('a', href=True)
    chapter_links = [link for link in all_links if '/chapter/' in link.get('href', '')]
    
    seen_urls = set()
    
    for a_tag in chapter_links:
        url = a_tag['href']
        
        # Skip if we've already seen this URL
        if url in seen_urls:
            continue
        seen_urls.add(url)
        
        # Get the text from the link
        raw_title = a_tag.get_text(strip=True)
        
        # Skip empty titles
        if not raw_title:
            continue
            
        # Clean the title - remove chapter numbers like "1.1", "2.2", etc.
        clean_title = re.sub(r'^\d+\.?\d*\s*', '', raw_title)
        clean_title = re.sub(r'^Chapter\s+\d+\.?\d*\s*', '', clean_title, flags=re.IGNORECASE)
        clean_title = clean_title.strip()
        
        if clean_title:
            links.append({
                "url": url,
                "subject": clean_title 
            })
    
    # Remove duplicates based on URL
    unique_links = []
    seen_urls = set()
    for link in links:
        if link['url'] not in seen_urls:
            unique_links.append(link)
            seen_urls.add(link['url'])
            
    print(f"Found {len(unique_links)} content subsections.")
    return unique_links

def clean_filename(subject):
    """
    Cleans a subject line to create a safe filename.
    e.g., "Introduction to the Atmosphere" -> "introduction_to_the_atmosphere.txt"
    """
    filename = subject.lower()
    filename = re.sub(r'[^a-z0-9\s-]', '', filename) 
    filename = re.sub(r'[\s-]+', '_', filename).strip('_') 
    return f"{filename}.txt"

def scrape_and_save_subsection(link_info, metadata):
    """
    Scrapes the text from a single subsection URL and saves it.
    Updates the metadata dictionary in the new, detailed format.
    """
    url = link_info['url']
    subject = link_info['subject']
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        # Try to find the main content
        content_div = soup.find('div', class_='entry-content')
        
        # If not found, try other common Pressbooks selectors
        if not content_div:
            content_div = soup.find('main')
        if not content_div:
            content_div = soup.find('article')
            
        if not content_div:
            print(f"Warning: No content found for {url}. Skipping.")
            return

        # Extract all paragraphs
        paragraphs = content_div.find_all('p')
        text_content = "\n\n".join([p.get_text(strip=True) for p in paragraphs])
        
        # Also try to get headings
        headings = content_div.find_all(['h1', 'h2', 'h3', 'h4'])
        if headings:
            heading_text = "\n\n".join([h.get_text(strip=True) for h in headings])
            text_content = heading_text + "\n\n" + text_content
        
        if not text_content.strip():
            print(f"Warning: No text content found for {subject}. Skipping.")
            return

        # 1. Create filename and file path
        short_filename = clean_filename(subject)
        filepath = os.path.join(CORPUS_DIR, short_filename)
        
        # 2. Save the text file
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(text_content)
            
        print(f"✓ Saved: {short_filename}")
            
        # 3. Create the metadata key
        json_key = f"{CORPUS_DIR}/{short_filename}" 

        # 4. Generate a context snippet
        context_snippet = (text_content[:250] + '...') if len(text_content) > 250 else text_content
        context_snippet = re.sub(r'\s+', ' ', context_snippet).strip() 

        # 5. Add metadata entry in the new format
        metadata[json_key] = {
            "subject": subject,
            "source": BOOK_TITLE,
            "context": context_snippet,
            "timestamp": datetime.now().isoformat(),
            "url": url,
            "difficulty": "undergraduate",
            "filetype": "txt"
        }

    except requests.RequestException as e:
        print(f"Error scraping {url}: {e}")
    except Exception as e:
        print(f"Unexpected error scraping {url}: {e}")

def load_metadata():
    """Loads existing metadata file or returns an empty dict."""
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print("Warning: metadata.json is corrupted. Starting fresh.")
            return {}
    return {}

def main():
    """Main execution function."""
    
    # Create the corpus directory if it doesn't exist
    os.makedirs(CORPUS_DIR, exist_ok=True)
    
    # Load existing metadata
    metadata = load_metadata()
    
    # Get all chapter links
    subsection_links = get_subsection_links()
    
    if not subsection_links:
        print("No links found. Exiting.")
        return

    print("\nScraping subsections...")
    for link_info in tqdm(subsection_links, desc="Scraping"):
        scrape_and_save_subsection(link_info, metadata)
        # Be polite to the server, wait a moment between requests
        time.sleep(0.5) 

    # Save the metadata
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\nScraping complete! ")
    print(f"Files saved to '{CORPUS_DIR}/'")
    print(f"Metadata updated in '{METADATA_FILE}'")
    print(f"Total chapters scraped: {len(metadata)}")

if __name__ == "__main__":
    main()