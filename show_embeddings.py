import sqlite3
import numpy as np

conn = sqlite3.connect("live_demo_identities.db")

print("\nFACE EMBEDDINGS")
rows = conn.execute(
    "SELECT identity_id, vector, pose_label FROM embeddings"
).fetchall()

for identity_id, blob, pose in rows:
    vector = np.frombuffer(blob, dtype=np.float32)
    print("Identity:", identity_id)
    print("Pose:", pose)
    print("Dimensions:", vector.shape)
    print("First 10 values:", vector[:10])

print("\nDEPTH EMBEDDINGS")
rows = conn.execute(
    "SELECT identity_id, vector FROM depth_embeddings"
).fetchall()

for identity_id, blob in rows:
    vector = np.frombuffer(blob, dtype=np.float32)
    print("Identity:", identity_id)
    print("Dimensions:", vector.shape)
    print("Values:", vector)

conn.close()