"""Layer 8: verify the DHARMA GitHub sources before downloading anything.

Lists the public repos in the erc-dharma org with size, license and default
branch, then reports the HEAD commit of the epigraphy repos we intend to use.
Nothing is assumed: every number printed here comes from the live API.
"""

import json
import sys
import urllib.request

UA = {"User-Agent": "layer8-verify", "Accept": "application/vnd.github+json"}


def get(url):
    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    repos = get("https://api.github.com/orgs/erc-dharma/repos?per_page=100&type=public")
    print(f"public repos: {len(repos)}\n")
    print(f"{'name':<38} {'size':>8} {'license':<14} {'branch':<10} archived")
    for repo in sorted(repos, key=lambda r: -r["size"]):
        license_id = (repo["license"] or {}).get("spdx_id")
        print(f"{repo['name']:<38} {repo['size']:>8} {str(license_id):<14} "
              f"{repo['default_branch']:<10} {repo['archived']}")

    print("\n=== HEAD commits for epigraphy repos ===")
    for name in sorted(r["name"] for r in repos):
        if "epigraphy" not in name and "documentation" not in name:
            continue
        try:
            info = get(f"https://api.github.com/repos/erc-dharma/{name}")
            commit = get(f"https://api.github.com/repos/erc-dharma/{name}"
                         f"/commits/{info['default_branch']}")
            print(f"{name}: branch={info['default_branch']} "
                  f"commit={commit['sha']} "
                  f"date={commit['commit']['committer']['date']} "
                  f"license={(info['license'] or {}).get('spdx_id')}")
        except Exception as exc:  # report, never invent
            print(f"{name}: FAILED {exc}")


if __name__ == "__main__":
    main()
