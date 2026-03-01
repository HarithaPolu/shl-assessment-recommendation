import requests
from bs4 import BeautifulSoup
import pandas as pd
import time

BASE_URL = "https://www.shl.com"
headers = {"User-Agent": "Mozilla/5.0"}

def safe_request(url):
    try:
        response = requests.get(url, headers=headers, timeout=10)
        return response
    except Exception as e:
        print("Request failed:", url)
        time.sleep(2)
        return None


def get_links():
    links = []

    for start in range(0, 500, 12):  # 500 is safe upper limit
        url = f"https://www.shl.com/products/product-catalog/?start={start}"
        print(f"Scraping page starting at {start}")

        response = safe_request(url)
        if response is None:
            continue

        soup = BeautifulSoup(response.text, "html.parser")

        page_links = []

        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "/products/product-catalog/view/" in href:
                full_url = BASE_URL + href if href.startswith("/") else href
                page_links.append(full_url)

        page_links = list(set(page_links))

        if len(page_links) == 0:
            print("No more pages found. Stopping.")
            break

        links.extend(page_links)
        time.sleep(0.5)  # polite delay

    return list(set(links))


def scrape_details(url):
    response = safe_request(url)
    if response is None:
        return None

    soup = BeautifulSoup(response.text, "html.parser")

    name_tag = soup.find("h1")
    name = name_tag.text.strip() if name_tag else ""

    meta_desc = soup.find("meta", {"name": "description"})
    description = meta_desc["content"] if meta_desc else ""

    return {
        "name": name,
        "url": url,
        "description": description
    }


def main():
    links = get_links()
    print("Total links found:", len(links))

    data = []

    for i, link in enumerate(links):
        print(f"Scraping {i+1}/{len(links)}")

        details = scrape_details(link)
        if details:
            data.append(details)

        # Save every 50 records (safety save)
        if (i+1) % 50 == 0:
            pd.DataFrame(data).to_csv("data/shl_raw_partial.csv", index=False)

        time.sleep(0.3)

    df = pd.DataFrame(data)
    df.to_csv("data/shl_raw.csv", index=False)
    print("Final file saved to data/shl_raw.csv")


if __name__ == "__main__":
    main()