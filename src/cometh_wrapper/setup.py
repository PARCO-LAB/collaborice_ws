from setuptools import setup

package_name = 'cometh_wrapper'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    package_data={
        package_name: ["cometh_node.sh"],  # include the shell script
    },
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='you@example.com',
    description='Wrapper node for cometh running in Python 3.7 venv',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'cometh_node = cometh_wrapper.cometh_entrypoint:main',
        ],
    },
)