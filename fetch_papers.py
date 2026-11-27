import json
import urllib.request
import xml.etree.ElementTree as ET

def fetch_arxiv(query="cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.CV", max_results=500):
    url = f"http://export.arxiv.org/api/query?search_query={query.replace(' ', '+')}&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
    req = urllib.request.urlopen(url)
    xml_data = req.read()

    root = ET.fromstring(xml_data)
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

    papers = []
    for entry in root.findall("atom:entry", ns):
        raw_id = entry.find("atom:id", ns).text.split("/abs/")[-1]
        title = " ".join(entry.find("atom:title", ns).text.split())
        abstract = " ".join(entry.find("atom:summary", ns).text.split())
        cat_el = entry.find("arxiv:primary_category", ns)
        category = cat_el.attrib["term"] if cat_el is not None else "cs.AI"

        papers.append({
            "id": raw_id,
            "title": title,
            "category": category,
            "abstract": abstract
        })

    with open("papers.json", "w", encoding="utf-8") as f:
        json.dump(papers, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(papers)} real arXiv papers to papers.json")

if __name__ == "__main__":
    fetch_arxiv()