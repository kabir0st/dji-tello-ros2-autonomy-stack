from setuptools import find_packages, setup

package_name = 'dashboard'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kabir0st',
    maintainer_email='kabirtamari@gmail.com',
    description='Mission control: drone state in the terminal, video in a window',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'up = dashboard.up:main',
        ],
    },
)
