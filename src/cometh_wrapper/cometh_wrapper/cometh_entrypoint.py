import os
import subprocess
import sys
import pkg_resources

def main():
    # Find the installed shell script inside the package
    script_path = pkg_resources.resource_filename("cometh_wrapper", "cometh_node.sh")
    sys.exit(subprocess.call([script_path] + sys.argv[1:]))