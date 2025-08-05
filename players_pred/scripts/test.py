import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import os

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1"
}

def scrape_transfermarkt_players(url, max_pages=10):
    all_players = []

    for page in range(1, max_pages + 1):
        print(f"Scraping page {page} of {max_pages}...")
        
        # Try different URL formats for pagination
        if page == 1:
            full_url = url
        else:
            # Try both formats
            full_url = f"{url}?page={page}"
            # Alternative format
            if "transfermarkt.com" in url:
                full_url = f"{url}/plus/?ajax=yw1&page={page}"
        
        response = requests.get(full_url, headers=HEADERS)
        
        if response.status_code != 200:
            print(f"Failed to fetch page {page}, status code: {response.status_code}")
            # Try alternative URL format
            full_url = f"{url}/page/{page}"
            response = requests.get(full_url, headers=HEADERS)
            if response.status_code != 200:
                print(f"Also failed with /page/{page} format")
                continue

        soup = BeautifulSoup(response.content, "html.parser")

        # Try different table selectors
        table = soup.find("table", class_="items") or soup.find("table", class_="table-sortable")
        if table is None:
            print(f"No player table found on page {page}.")
            # Debug: print available tables
            if page <= 2:
                tables = soup.find_all("table")
                print(f"Found {len(tables)} tables on page {page}")
                for i, t in enumerate(tables):
                    print(f"Table {i}: classes = {t.get('class', [])}")
            continue

        rows = table.find_all("tr")
        players_on_page = 0
        page_players = []  # Track players found on this specific page
        print(f"Found {len(rows)} rows in table")
        
        for row_idx, row in enumerate(rows):
            cols = row.find_all("td")
            if len(cols) < 6:  # Skip header rows and incomplete rows
                continue
            
            # Only debug first few rows of first page
            if page == 1 and row_idx < 3:
                print(f"DEBUG Row {row_idx}: {len(cols)} columns")
                for i, col in enumerate(cols[:9]):  # Show more columns
                    text = col.get_text(strip=True)[:50]
                    imgs = col.find_all("img")
                    img_info = ""
                    if imgs:
                        for img in imgs:
                            src = img.get("src", "")
                            alt = img.get("alt", "")
                            if src:
                                img_info += f" [img: {alt}|{src[-20:]}]"
                    print(f"  Col {i}: '{text}'{img_info}")
                print()
            
            try:
                # Let's try different column mappings based on the debug output
                name = "Unknown"
                position = "Unknown"
                age = "Unknown"
                nationality = "Unknown"
                club = "Unknown"
                market_value = "Unknown"
                
                # Try to find name in different columns
                for col_idx in range(min(6, len(cols))):
                    col = cols[col_idx]
                    links = col.find_all("a")
                    if links:
                        # Look for player name link
                        for link in links:
                            href = link.get("href", "")
                            if "profil/spieler" in href or "player" in href:
                                name = link.get_text(strip=True)
                                break
                        if name != "Unknown":
                            break
                
                # Try to find age
                for col_idx in range(len(cols)):
                    text = cols[col_idx].get_text(strip=True)
                    if text.isdigit() and 15 <= int(text) <= 45:
                        age = text
                        break
                
                # Find nationality from flag images - be more specific
                nationality = "Unknown"
                for col_idx in range(len(cols)):
                    imgs = cols[col_idx].find_all("img")
                    for img in imgs:
                        alt = img.get("alt", "").strip()
                        title = img.get("title", "").strip()
                        src = img.get("src", "").lower()
                        
                        # Look for flag indicators in the image source
                        if ("flagge" in src or "flag" in src or "tiny" in src):
                            # Make sure the alt text is not the player name
                            if (alt and alt != name and alt not in name and 
                                name not in alt and len(alt) > 1 and len(alt) < 50):
                                nationality = alt
                                break
                            elif (title and title != name and title not in name and 
                                  name not in title and len(title) > 1 and len(title) < 50):
                                nationality = title
                                break
                    
                    if nationality != "Unknown":
                        break
                
                # Find club from logo images - be more specific
                club = "Unknown"
                for col_idx in range(len(cols)):
                    imgs = cols[col_idx].find_all("img")
                    for img in imgs:
                        alt = img.get("alt", "").strip()
                        title = img.get("title", "").strip()
                        src = img.get("src", "").lower()
                        
                        # Look for club logo indicators
                        if (("logo" in src or "wappen" in src or "tiny" in src) and 
                            alt != nationality and alt != name):
                            if (alt and alt != nationality and alt != name and 
                                len(alt) > 2 and len(alt) < 100):
                                club = alt
                                break
                            elif (title and title != nationality and title != name and 
                                  len(title) > 2 and len(title) < 100):
                                club = title
                                break
                    
                    if club != "Unknown":
                        break
                
                # Market value is usually in the last column with € symbol
                for col_idx in range(len(cols)-1, -1, -1):
                    text = cols[col_idx].get_text(strip=True)
                    if "€" in text:
                        market_value = text
                        break
                
                # Try to extract position from player name cell or nearby
                if name != "Unknown":
                    # Look for position indicators in the same cell or adjacent cells
                    name_cell_idx = None
                    for i, col in enumerate(cols):
                        if name in col.get_text():
                            name_cell_idx = i
                            break
                    
                    if name_cell_idx is not None:
                        # Check for position in the same cell
                        full_text = cols[name_cell_idx].get_text(strip=True)
                        positions = ["Winger", "Forward", "Midfield", "Back", "Keeper", "Goalkeeper"]
                        for pos in positions:
                            if pos in full_text:
                                position = pos
                                break

                # Only add if we have at least name and market value
                if name != "Unknown" and market_value != "Unknown":
                    player = {
                        "name": name,
                        "position": position,
                        "age": age,
                        "nationality": nationality,
                        "club": club,
                        "market_value": market_value
                    }
                    
                    # Check if this player is already in our page_players (avoid immediate duplicates)
                    player_exists = any(p["name"] == name for p in page_players)
                    if not player_exists:
                        page_players.append(player)
                        players_on_page += 1
                        if page == 1 and row_idx < 5:  # Debug first few of first page only
                            print(f"Added player: {name}, {age}, {nationality}, {club}, {market_value}")
                
            except Exception as e:
                if page <= 2:  # Only show errors for first two pages
                    print(f"Error parsing row {row_idx}: {e}")
                continue

        # Add page players to all players
        all_players.extend(page_players)
        print(f"Page {page}: Found {players_on_page} new players (Total so far: {len(all_players)})")
        
        # If we got no new players, maybe pagination isn't working
        if players_on_page == 0 and page > 1:
            print(f"No new players on page {page}, pagination might not be working. Stopping.")
            break
            
        time.sleep(2)  # Polite delay

    # ✅ Ensure the output directory exists before saving
    os.makedirs("data/raw", exist_ok=True)

    if not all_players:
        print("❌ No players were scraped!")
        return

    df = pd.DataFrame(all_players)
    
    # Remove duplicates more carefully - only remove exact matches
    initial_count = len(df)
    df = df.drop_duplicates(subset=['name', 'club'], keep='first')
    removed_count = initial_count - len(df)
    
    if removed_count > 0:
        print(f"Removed {removed_count} duplicate players")
    
    # Clean market values - ensure they're in a consistent format
    df['market_value'] = df['market_value'].str.replace('€', '').str.replace('m', '').str.strip()
    
    df.to_csv("data/raw/players_transfermarkt.csv", index=False)

    print(f"✅ Data saved to data/raw/players_transfermarkt.csv with {len(df)} players")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())
    print(f"\nLast few rows:")
    print(df.tail())
    
    return all_players  # Return the scraped data

# Run the function if this file is executed directly
if __name__ == "__main__":
    # Try multiple URLs to get more diverse player data
    urls = [
        "https://www.transfermarkt.com/spieler-statistik/wertvollstespieler/marktwertetop",  # Most valuable
        "https://www.transfermarkt.com/spieler-statistik/wertvollstespieler/marktwertetop/plus/0/galerie/0?alter=alle&land_id=alle&spielerposition_id=alle&liga_id=alle&yt0=Show",  # With parameters
    ]
    
    all_scraped_players = []
    
    for url_idx, url in enumerate(urls):
        print(f"\n=== Scraping URL {url_idx + 1}/{len(urls)} ===")
        players = scrape_transfermarkt_players(url, max_pages=10)
        if players:
            all_scraped_players.extend(players)
            print(f"Got {len(players)} players from URL {url_idx + 1}")
    
    # Save combined results
    if all_scraped_players:
        df_combined = pd.DataFrame(all_scraped_players)
        df_combined = df_combined.drop_duplicates(subset=['name', 'club'], keep='first')
        df_combined['market_value'] = df_combined['market_value'].str.replace('€', '').str.replace('m', '').str.strip()
        df_combined.to_csv("data/raw/players_transfermarkt.csv", index=False)
        print(f"\n🎉 FINAL: Saved {len(df_combined)} unique players to CSV")
    else:
        # Fallback to single URL
        url = "https://www.transfermarkt.com/spieler-statistik/wertvollstespieler/marktwertetop"
        scrape_transfermarkt_players(url, max_pages=5)
