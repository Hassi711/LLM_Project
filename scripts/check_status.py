import sqlite3
import requests
from bs4 import BeautifulSoup

def check_db():
    try:
        conn = sqlite3.connect('work/corpus_work.sqlite3')
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        print("Tables in sqlite:", tables)
        for t in ["raw_docs", "clean_docs", "selected"]:
            if t in tables:
                cnt = conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                print(f"{t}: count={cnt}")
        conn.close()
    except Exception as e:
        print("DB check error:", e)

def check_lindat():
    try:
        url = 'https://ufal.mff.cuni.cz/node/998'
        r = requests.get(url, timeout=10)
        soup = BeautifulSoup(r.text, 'html.parser')
        print("UFAL node 998 title:", soup.title.string if soup.title else None)
        links = [(a.get_text(strip=True), a['href']) for a in soup.find_all('a', href=True) if 'lindat' in a['href'] or 'download' in a['href'].lower() or '.zip' in a['href'] or '.tgz' in a['href']]
        print("UFAL node 998 links:", links)
    except Exception as e:
        print("UFAL check error:", e)

if __name__ == "__main__":
    check_db()
    check_lindat()
