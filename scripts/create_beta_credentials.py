"""Generate independent invite passwords and a session key; never write secrets to disk."""
import argparse
import hashlib
import json
import re
import secrets
from cryptography.fernet import Fernet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("users", nargs="+")
    args = parser.parse_args()
    if len(args.users) > 30 or len(set(args.users)) != len(args.users) or not all(
            re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", u) for u in args.users):
        parser.error("Supply 1–30 distinct usernames: letters, digits, underscores or hyphens.")
    passwords = {user: secrets.token_urlsafe(32) for user in args.users}
    print("Share each password privately with its intended tester. Do not commit this output.")
    for user, password in passwords.items():
        print(f"{user}: {password}")
    print("\nTRIP_TESTER_HASHES=" + json.dumps({
        u: hashlib.sha256(p.encode()).hexdigest() for u, p in passwords.items()}, separators=(",", ":")))
    print("TRIP_SESSION_KEY=" + Fernet.generate_key().decode())
    print("Keep the existing session key on subsequent deployments unless deliberately clearing old sessions.")


if __name__ == "__main__":
    main()