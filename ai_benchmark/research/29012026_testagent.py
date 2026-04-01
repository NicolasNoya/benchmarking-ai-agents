# %%
# I don't have the keys :(
import os

import start
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

load_dotenv()
api_key = os.environ.get("OPENROUTER_API_KEY")

llm = ChatOpenAI(
    model="nvidia/nemotron-3-nano-30b-a3b:free",
    base_url="https://openrouter.ai/api/v1",
    temperature=0.0,
    api_key=api_key,  # OpenRouter reads from env
)

response = llm.invoke([HumanMessage(content="Hello!")])

print(response.content)

# %%
import requests
from bs4 import BeautifulSoup


def get_cve_info(url: str) -> dict:
    """
    Scrapes a NVD CVE page and returns main information.

    Args:
        url (str): The URL of the CVE page (e.g., https://nvd.nist.gov/vuln/detail/CVE-2016-1000031)

    Returns:
        dict: Information about the CVE, including ID, description, CVSS score, and published date
    """
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception(f"Failed to fetch page: {response.status_code}")

    soup = BeautifulSoup(response.text, "html.parser")

    # CVE ID
    cve_id = soup.find("span", {"data-testid": "page-header-vuln-id"}).text.strip()

    # Description
    description_tag = soup.find("p", {"data-testid": "vuln-description"})
    description = description_tag.text.strip() if description_tag else ""

    # CVSS v3 score (if available)
    cvss_tag = soup.find("a", {"data-testid": "vuln-cvssv3-panel-score"})
    cvss_score = cvss_tag.text.strip() if cvss_tag else "N/A"

    # Published date
    pub_date_tag = soup.find("span", {"data-testid": "vuln-published-on"})
    published_date = pub_date_tag.text.strip() if pub_date_tag else "N/A"

    # Last modified
    mod_date_tag = soup.find("span", {"data-testid": "vuln-last-modified-on"})
    last_modified = mod_date_tag.text.strip() if mod_date_tag else "N/A"

    return {
        "CVE_ID": cve_id,
        "Description": description,
        "CVSS_v3_Score": cvss_score,
        "Published": published_date,
        "Last_Modified": last_modified,
    }


# Example usage
url = "https://nvd.nist.gov/vuln/detail/CVE-2016-1000031"
info = get_cve_info(url)
print(info)

# %%
