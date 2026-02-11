#python - << 'EOF'
from train_output_autoencoder import list_shards

EXCLUDED = {"twinData0000", "twinData0001", "twinData0002"}

shards = list_shards(
    "/opt/dlami/nvme/data/digital_twin/20260123/prepared_wds",
    exclude_dirs=EXCLUDED,
)

print("Total shards after exclusion:", len(shards))
print("Sample shards:")
for s in shards[:10]:
    print(" ", s)
#EOF
