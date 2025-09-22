import os
import subprocess
import sys
import pkg_resources

def main():
    # Get the installed location of cometh_wrapper
    package_path = pkg_resources.resource_filename("cometh_wrapper", "cometh_node.sh")
    sys.exit(subprocess.call([package_path] + sys.argv[1:]))