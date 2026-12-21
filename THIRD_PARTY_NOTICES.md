# Third-party resources

The MIT license covers the study authors' code, documentation and five trained mechanics-observer weights. Third-party code, dependencies and model assets retain their respective license terms. The authors will confirm the copyright holder named in the license before publication.

| Resource | Upstream reference | Status in this package |
|---|---|---|
| RealMan RM63-B arm | [RealMan model catalog](https://github.com/RealManRobot/rm_models) | Manufacturer geometry acquired by the user |
| Inspire Robots RH56DFX-R right hand | [Inspire Robots RH56DFX product page](https://en.inspire-robots.com/product/rh56dfx/) | Manufacturer geometry acquired by the user |
| RealSense D435i camera | [RealSense product support](https://www.realsenseai.com/support/) | Manufacturer geometry acquired by the user |
| Study-specific camera mount and combined robot MJCF | Corresponding rights holders | Obtain the authorized mount export and assembled include separately |

The manufacturer models, converted meshes and combined `robot_system.xml` are external uses of third-party assets. Obtain the device files from the respective manufacturers and confirm their terms for local conversion and use. Request the exact authorized simulation exports and the assembled MJCF from the relevant rights holders to reproduce the reference scene. The file manifest identifies study inputs without distributing them. See the [mesh manifest](docs/mesh_manifest.json) and [asset setup instructions](README.md#obtain-and-prepare-the-robot-assets).

Install the Python dependencies separately using `requirements.txt`. The inspected distributions identify MuJoCo as Apache-2.0, Gymnasium and the two Stable-Baselines3 distributions as MIT, and PyTorch as BSD-3-Clause. NumPy and the bundled components of installed packages carry their own notices. Consult each distribution for its license and dependency notices.

The material coefficients in the Burgers model follow the citrus creep tests and regression equations reported by Zhang et al. The simulator friction reference uses Xu et al.'s orange–silicone experiments. See the [citrus creep model](https://doi.org/10.1007/s11694-025-03941-z) and [friction reference](https://doi.org/10.11975/j.issn.1002-6819.2018.12.007).
