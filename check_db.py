import sqlite3

conn = sqlite3.connect("live_demo_identities.db")

for table in ["identities", "embeddings", "depth_embeddings"]:
    print("\n" + "=" * 60)
    print(table)
    print("=" * 60)

    columns = conn.execute(f"PRAGMA table_info({table})").fetchall()

    for column in columns:
        print(f"Column: {column[1]} | Type: {column[2]}")

conn.close()