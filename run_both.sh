
#!/bin/bash
set -e

echo "Starting backward simulation..."
python bakIntegrateControl.py

echo "Starting forward simulation..."
python forwardIntegrateControl.py

echo "Both simulations completed."
