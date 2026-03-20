"""
CLI to create a user for SRT Chatbot.

Usage:
    python create_user.py <username> <password>
"""

import sys

from auth import hash_password, load_users, save_users


def main():
    if len(sys.argv) != 3:
        print("Usage: python create_user.py <username> <password>")
        sys.exit(1)

    username = sys.argv[1]
    password = sys.argv[2]

    users = load_users()

    # Check if username already exists
    for user in users:
        if user["username"] == username:
            print(f"Error: User '{username}' already exists.")
            sys.exit(1)

    users.append({
        "username": username,
        "password_hash": hash_password(password),
    })
    save_users(users)
    print(f"User '{username}' created successfully.")


if __name__ == "__main__":
    main()
