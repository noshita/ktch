# Changelog

## [0.13.0](https://github.com/noshita/ktch/compare/v0.12.0...v0.13.0) (2026-12-11)


### ⚠ BREAKING CHANGES

* **landmark:** GeneralizedProcrustesAnalysis with curves and scaling=False now raises NotImplementedError, where it ignored curves without notice.

### Features

* **landmark:** 💥 slide surface semilandmarks on 3D specimens ([99f152b](https://github.com/noshita/ktch/commit/99f152b0850508fa4b63af4a6d7b333d1d522560))


### Code Refactoring

* **harmonic:** ♻️ move DHA registration onto _BaseRegistration ([8255f6f](https://github.com/noshita/ktch/commit/8255f6f1638402d6704565455b4096421abeb20a))
* **harmonic:** ♻️ move EFA registration onto _BaseRegistration ([f839fbb](https://github.com/noshita/ktch/commit/f839fbba3a56f5c6125b44a72bf55fcf6fee0750))

## [0.12.0](https://github.com/noshita/ktch/compare/v0.11.1...v0.12.0) (2026-12-04)


### ⚠ BREAKING CHANGES

* **harmonic:** EllipticFourierAnalysis, DiskHarmonicAnalysis and SphericalHarmonicAnalysis raise ValueError in inverse_transform for coefficients that are not finite (nan or inf), where they returned nan coordinates. The message names the samples.
* **harmonic:** EllipticFourierAnalysis with registration="first_order" (align_parameter True or False, 2D and 3D) now outputs 0 for the offsets (index 0 of each axis) instead of the position. registration=None keeps the position. inverse_transform reads the offsets as they are: registered coefficients that hold a position, such as those of earlier versions, are reconstructed at that position instead of at the origin. The return_transform columns hold no position; take it from the offsets of registration=None.
* **harmonic:** SphericalHarmonicAnalysis and SphericalHarmonicRegistration with first_order and the default sign_method now take the sign pattern of the degree-1 axes that turns the parameter sphere least, as EllipticFourierAnalysis and DiskHarmonicAnalysis do, instead of the one that makes the third moment of the surface positive along each axis. A parameter sphere already aligned to the ellipsoid, as in SPHARM-PDM .coef files, is kept; a left-handed degree-1 block takes the reflection through the equator, the same for every such specimen. Every estimator with registration moment and the default sign_method now chooses the signs of the principal axes by the skewness of the shape along them (sign_method="shape"), with the moments taken over the arc length or the area, then by the pose. Outputs change by a sign per principal axis, or per coefficient for SPHARM first_order; pass sign_method for another rule. With the default, transform now warns for moment on shapes the rule leaves tied, such as exact ellipses and spheroids. The shape is integrated on a grid: SphericalHarmonicRegistration moment takes about 0.03 s per surface of degree 25 after a first call that builds its tables.
* **harmonic:** transform now issues a SignAmbiguityWarning, once per call, when sign_method leaves samples tied or within 3 numerical floors of changing its choice. With the defaults this happens for EllipticFourierAnalysis and DiskHarmonicAnalysis first_order at an exact tie of the start point (an end of the minor axis); with an explicit sign_method, for exactly symmetric shapes. Code that runs with warnings as errors must expect it.
* **harmonic:** SphericalHarmonicRegistration and SphericalHarmonicAnalysis with first_order and align_parameter=False now rotate the codomain by the polar factor of the unnormalized degree-1 block, instead of that of its normalized columns. Outputs change only where the degree-1 columns are not orthogonal; for SPHARM-PDM .coef files the change is of the order of the files' rounding. A flat first-order ellipsoid now raises ValueError, and the UserWarning on non-orthogonal degree-1 columns is no longer issued.
* **harmonic:** EllipticFourierAnalysis first_order now reverses a clockwise 2D outline before returning its coefficients. Outputs change for clockwise 2D outlines, and for 3D curves and disks whose first order is a segment.
* **harmonic:** reflect=True now raises NotImplementedError for moment in every family and for SPHARM first_order, which accepted it before. To compare mirror images, mirror one side before registration.
* **harmonic:** EllipticFourierAnalysis.transform raises ValueError for a t that is not non-decreasing or not finite, where it returned coefficients.
* **harmonic:** first_order registration of EllipticFourierAnalysis, DiskHarmonicAnalysis and the SPHARM classes raises ValueError for a sample whose first-order ellipse is a segment under scale_method="ellipse_area" (the default of DHA and of EFA in 3D) or whose first-order ellipsoid is flat under "ellipsoid_volume" (use "semi_major_axis"), and for a sample whose first harmonic is at most 1e-12 times the norm of its non-constant coefficients. DHA and SPHARM now register shapes smaller than 1e-12 in the units of the coordinates, which raised.

### Features

* ✨ declare support for Python 3.14 ([c57643f](https://github.com/noshita/ktch/commit/c57643fe5c4f8743948a42a95ea4567ddad50d7f))
* **harmonic:** ✨ add canonical_form_report for registered coefficients ([074dab6](https://github.com/noshita/ktch/commit/074dab6092536a04c313e8892044e98f6fdd4876))
* **harmonic:** ✨ add flip_distances to compare flip candidates ([a0b743f](https://github.com/noshita/ktch/commit/a0b743f7c418c2bd21916295bdc10ab76b3a2e1c))
* **harmonic:** ✨ add reversal to choose whether first_order may reverse the parameterization ([5a14af1](https://github.com/noshita/ktch/commit/5a14af17bd41f1c30daccd94a1cdf3841aa6e6dd))
* **harmonic:** ✨ add sign_method and flip to choose within the residual group ([7839750](https://github.com/noshita/ktch/commit/783975070b5510ed4cb2db76cbc549b3ebaa7fc2))
* **harmonic:** ✨ add sign_method="shape" and sign_axes to choose by the skewness of the shape ([12d070b](https://github.com/noshita/ktch/commit/12d070b6749b8149333c101c49ff3e37b9d4e33e))
* **harmonic:** ✨ check the parameter t passed to EllipticFourierAnalysis.transform ([2d9cf11](https://github.com/noshita/ktch/commit/2d9cf11b38f11567ba52884fe3bf705229725d30))
* **harmonic:** ✨ warn when rotations move registered specimens apart ([7cdc22a](https://github.com/noshita/ktch/commit/7cdc22a1d5c836b71122d635e93340cd7f1186fd))
* **harmonic:** ✨ warn when sign_method is unsure of its choice ([04e6700](https://github.com/noshita/ktch/commit/04e6700ef477e2bf10fdc0ef5f56d045ac99e99d))
* **harmonic:** 💥 align the running direction of 2D outlines in EFA first_order ([c3ba71c](https://github.com/noshita/ktch/commit/c3ba71c195c64ef1e5826b691b1f12da9a7d3800))
* **harmonic:** 💥 check the input of every harmonic inverse_transform ([482446c](https://github.com/noshita/ktch/commit/482446c9526e52ecbe6d40da2255877c5b7a98fa))
* **harmonic:** 💥 implement align_parameter=False in EFA and DHA, and match it in SPHARM ([cbf220f](https://github.com/noshita/ktch/commit/cbf220f03ef5ae1e6379f029edb209de80293998))
* **harmonic:** 💥 reserve reflect=True in every registration method ([ff7e8e2](https://github.com/noshita/ktch/commit/ff7e8e203ffe38f72aae96b2d136472416099f02))
* **harmonic:** 💥 resolve sign_method="auto" to "parameter" for first_order and "shape" for moment ([1df779a](https://github.com/noshita/ktch/commit/1df779abd8a63c1d176264127d9819d56137cd06))
* **harmonic:** 💥 set the EFA offsets to 0 in registered output ([667bcfd](https://github.com/noshita/ktch/commit/667bcfdfcc0bbeb87c6f1fc04f46e5e4ab13def1))
* **io:** ✨ read ImageJ ROI files and ROI sets ([e869bd5](https://github.com/noshita/ktch/commit/e869bd50a2eaac060a8aa470925f68cbee2a599a))
* **io:** ✨ write ImageJ ROI files and ROI sets ([deff646](https://github.com/noshita/ktch/commit/deff646bd2bf815aef35a932411f3bada1aa4423))


### Bug Fixes

* **deps:** 🐛 declare dependency floors that actually install and import ([beaf14b](https://github.com/noshita/ktch/commit/beaf14b3888a9559330e17a02c281766640a6d24))
* **deps:** 🐛 lower the pandas floor to what Colab ships ([1447226](https://github.com/noshita/ktch/commit/14472265ff3263128df152ab79ad258ba8618185)), closes [#242](https://github.com/noshita/ktch/issues/242)
* **deps:** 🐛 lower the plotly floor to what Colab ships ([724f7fe](https://github.com/noshita/ktch/commit/724f7fe1d8f0393874966c20dd2eded6871030ab))
* **harmonic:** 🐛 keep 3D first-order rotations exact near gimbal lock ([a4f4386](https://github.com/noshita/ktch/commit/a4f43861cd8d7773fba3ca63f926e77761c85954))
* **harmonic:** 🐛 raise on a degenerate first order, naming the sample ([a6f78e0](https://github.com/noshita/ktch/commit/a6f78e0885cd782a216cbd5c2838bdfbbf510e02))
* **harmonic:** 🐛 read EFA inverse_transform input by position ([b7695f4](https://github.com/noshita/ktch/commit/b7695f4ae9525416ede43674aed1160b876ae45d))


### Documentation

* 📚 add a glossary and align the coiling terminology ([d6c84a3](https://github.com/noshita/ktch/commit/d6c84a31b88f4b945cee1fe0e535cdd146909080))
* 📚 base the supported-versions policy on Colab runtimes ([37f9fd2](https://github.com/noshita/ktch/commit/37f9fd2b399ff1b4f0a27b661cbd6c8412b92070))
* 📚 date the sitemap entries from each page's git history ([68a95f4](https://github.com/noshita/ktch/commit/68a95f41692d9b0e18b49c6249ca9e715519616c))
* 📚 describe the CI matrix and the sitemap dating script ([bc25495](https://github.com/noshita/ktch/commit/bc25495395e9e1b5a3246b272d947680807733fd))
* 📚 describe the per-version docs builds and maintenance branches ([0a98c7c](https://github.com/noshita/ktch/commit/0a98c7c9adbc9ab20794947aa69104b6bedf8a69))
* 📚 fix the docstrings and template that Sphinx warned about ([b6561fc](https://github.com/noshita/ktch/commit/b6561fc47ae3b1068888dcf5bb64176efd530b81))
* 📚 list ImageJ ROI among the supported formats ([3e2beb9](https://github.com/noshita/ktch/commit/3e2beb93fa418e6f82f75db6a81d0bafd65881d3))
* 📚 make the README links work off GitHub ([5a65a1d](https://github.com/noshita/ktch/commit/5a65a1d4890350197e886d0ac718f62ef3af6c86))
* 📚 note the redirect check on the release PR ([d53d3ac](https://github.com/noshita/ktch/commit/d53d3ac34595e82d5e012a11843c201010bd58f5))
* 📚 update the outline tutorial on the direction of outlines ([dab8393](https://github.com/noshita/ktch/commit/dab83932a430e3f90d8ae85af86d3dc2d567a402))
* 📚 write down how the supported version floors move ([539db10](https://github.com/noshita/ktch/commit/539db106bfdac394f448bb48a9c3b896f7312e4c))
* 📚 write one sentence per line in Markdown prose ([3cd3b1a](https://github.com/noshita/ktch/commit/3cd3b1a2989829454f0ed2b0642040a6eb2509b9))
* **harmonic:** 📚 explain registration and the side of 3D shapes ([24826b7](https://github.com/noshita/ktch/commit/24826b718d95e5d88e36836fabfb4d3231824a31))
* **harmonic:** 📚 split ", so" clauses in comments and messages ([d8bcc01](https://github.com/noshita/ktch/commit/d8bcc01c543fda590acf80ea03007d35173de476))
* **io:** 📚 add a how-to for ImageJ ROI files ([dd9269a](https://github.com/noshita/ktch/commit/dd9269a6a320f35dcf3608bf07a89381d879c0a6))

## [0.11.1](https://github.com/noshita/ktch/compare/v0.11.0...v0.11.1) (2026-09-12)


### Bug Fixes

* 🐛 keep local-only files out of the source distribution ([33377e0](https://github.com/noshita/ktch/commit/33377e09bca057353217f6adc64a2cbd049d3251))


### Documentation

* 📚 check the source distribution before releasing ([926cf01](https://github.com/noshita/ktch/commit/926cf01cb681f242b6dcce028735ef8aa558d3e5))

## [0.11.0](https://github.com/noshita/ktch/compare/v0.10.1...v0.11.0) (2026-09-12)


### Features

* **harmonic:** ✨ add codomain-only first-order registration ([28c1afc](https://github.com/noshita/ktch/commit/28c1afc7b2aaef3f94b77945af1dafffaa5f05a4))
* **harmonic:** ✨ add domain-aware SPHARM coefficient rotation ([cb1160b](https://github.com/noshita/ktch/commit/cb1160b6394a1d84a9dec5224d7ac78891a659cb))
* **io:** ✨ add write_spharmpdm_coef ([7f94041](https://github.com/noshita/ktch/commit/7f940418f23b8d2578bbc56745040b4f3847186d))


### Bug Fixes

* **harmonic:** 🐛 scale by the cube root of the ellipsoid volume ([48e5e68](https://github.com/noshita/ktch/commit/48e5e68ecfa7a4dd794d4dee4c8067863031cc6d))
* **harmonic:** 🐛 validate n_max in DHA inverse_transform ([030265e](https://github.com/noshita/ktch/commit/030265e16c72c4faaba12676086554c175eaca01))


### Performance Improvements

* **harmonic:** ⚡️ build the inverse-transform basis once per batch ([1b7e43c](https://github.com/noshita/ktch/commit/1b7e43cc32c9a3c9396c61e624b88c212e06f26b))


### Documentation

* 📚 document dirhtml build, redirects, and the indexing reality ([db413c6](https://github.com/noshita/ktch/commit/db413c697ee83134520937430ab7b1f9f379a1e6))
* 📚 emit clean directory-style canonical URLs ([4d0e0e7](https://github.com/noshita/ktch/commit/4d0e0e754c173634f9d8c9781dc7a22c3eca8695))
* 📚 exclude opensearch/ from the sitemap under dirhtml ([60a6abb](https://github.com/noshita/ktch/commit/60a6abb45984a9cdccd45e95944bb8c7dddaae9c))
* 📚 keep old .html URLs alive after the dirhtml switch ([363defd](https://github.com/noshita/ktch/commit/363defd9a9c1023f93a7a890c015130bd2954a7c))
* 📚 point contributing guide URL to stable docs ([f68c1c3](https://github.com/noshita/ktch/commit/f68c1c3599c8e4afb22f12fb42c0fa7a68b500be))
* 📚 point project URLs to stable docs ([dec1d46](https://github.com/noshita/ktch/commit/dec1d46cfe0de6851c2cf6c218c368c818bb7aa9))
* 📚 redirect documentation URLs from earlier layouts ([faeaafe](https://github.com/noshita/ktch/commit/faeaafec01f65c57b623fb3c98bb9f44a461399c))
* 📚 remove Google Analytics from the documentation site ([87b8a7f](https://github.com/noshita/ktch/commit/87b8a7f8abe633e880f12d88fcf63081ff8e2aac))
* 📚 state the problem and audience on the landing page ([9059c62](https://github.com/noshita/ktch/commit/9059c625b0efe5c7ae130dbf6dbf78af02345405))
* 📚 state the support pathway and the PR policy rationale ([3a46a84](https://github.com/noshita/ktch/commit/3a46a84c144ee8e4764178d979ebc7484bdc8d9c))
* 📚 switch documentation to the dirhtml builder ([124e138](https://github.com/noshita/ktch/commit/124e1383db76fa53a72a2c68a00e30d208f24bdb))
* 📚 update versions.json for v0.10.1 ([4bafb47](https://github.com/noshita/ktch/commit/4bafb47d900f457bb5a41c6c961373c095ef070e))
* 📚 use :doc: roles for landing page navigation links ([18ee054](https://github.com/noshita/ktch/commit/18ee054a1491fad1174cc152b52b38abd74cee24))
* **coiling:** 📚 teach RaupModel and GrowingTubeModel in both directions ([eb75a95](https://github.com/noshita/ktch/commit/eb75a9557296518385052f8d1d086ca12a2689b0))
* **harmonic:** 📚 explain sign patterns and the SPHARM-PDM frame ([9ce9df2](https://github.com/noshita/ktch/commit/9ce9df2f7f062ae79dc5d040dccc418fd135f6b7))
* **plot:** 📚 stop advertising n_jobs for morphospace plots ([4647b57](https://github.com/noshita/ktch/commit/4647b5770af5c61f9db613a15d5fc4f551975dff))


### Miscellaneous Chores

* 🔧 align the advertised API with what ships ([e1e333d](https://github.com/noshita/ktch/commit/e1e333da789cc73de654393bdab22b144e3c56d5))
* **deps-dev:** bump jupyterlab from 4.6.1 to 4.6.2 ([c70979a](https://github.com/noshita/ktch/commit/c70979a2cdf2a48724dbff9e8de26beee1e2cfab))
* **deps-dev:** bump jupyterlab from 4.6.1 to 4.6.2 ([c9f661d](https://github.com/noshita/ktch/commit/c9f661d17e0d21dd6bc563be4476746934af8265))
* **deps:** 🔧 refresh the lockfile ([2deddcd](https://github.com/noshita/ktch/commit/2deddcd8177b0cd8c3e306ef0067bd1f3fb91271))
* **deps:** bump actions/setup-python from 6 to 7 ([318916b](https://github.com/noshita/ktch/commit/318916bcc2c2d83df55cd5c93317b6adc926a56e))
* **deps:** bump actions/setup-python from 6 to 7 ([f48aad3](https://github.com/noshita/ktch/commit/f48aad36ab490199de1d533cfe7955301aeaccfb))
* **deps:** bump astral-sh/setup-uv from 8.3.2 to 10.0.1 ([3a821ce](https://github.com/noshita/ktch/commit/3a821ce0f634428200e31f76a5574f72e85aaedb))
* **deps:** bump astral-sh/setup-uv from 8.3.2 to 10.0.1 ([c2ee125](https://github.com/noshita/ktch/commit/c2ee125cc7858732ae30434e1d60a3c4eb762172))
* **paper:** 🔧 add the JOSS paper skeleton and draft PDF workflow ([aed8b03](https://github.com/noshita/ktch/commit/aed8b032f86c2094b2a4510fcae1a2adf12b9039))
* release 0.11.0 ([1a1cc1f](https://github.com/noshita/ktch/commit/1a1cc1f805e5140b33a41779564696d53aa7877c))


### Code Refactoring

* **harmonic:** ♻️ name the parameter rotation for its domain ([2e31a3e](https://github.com/noshita/ktch/commit/2e31a3ef72d7fa453fbdb17dd00e67f06aa75c34))

## [0.10.1](https://github.com/noshita/ktch/compare/v0.10.0...v0.10.1) (2026-07-14)


### Features

* **coiling:** ✨ add panel input normalization for estimators ([3446703](https://github.com/noshita/ktch/commit/34467038e2aee86e2afce5dcc25082e41f5b3dd0))
* **coiling:** ✨ estimate growing tube parameters from a surface ([edd68bc](https://github.com/noshita/ktch/commit/edd68bc586feee097bb9a463bbed2775d3a08df1))
* **coiling:** ✨ estimate raup parameters from a surface ([6f14647](https://github.com/noshita/ktch/commit/6f146471335b6cccefefccb68acef1f293d12d14))
* **coiling:** ✨ implement parameter estimation (transform) ([0ed5d4a](https://github.com/noshita/ktch/commit/0ed5d4a02fc53c7b55d2d2bbc6b928b7a5571ed7))
* **harmonic:** ✨ add SphericalHarmonicRegistration transformer ([412f94b](https://github.com/noshita/ktch/commit/412f94bca6512d24aa4db33e1e587c2479ccbc47))


### Performance Improvements

* ⚡️ speed up Wigner-D rotation and SPHARM registration ([5ed87c5](https://github.com/noshita/ktch/commit/5ed87c5a2c0fbdac8b959ae344430295addd5044))


### Documentation

* 📚 point documentation link to stable ([3679ed4](https://github.com/noshita/ktch/commit/3679ed474515ca9b469eb156d129c7f4fe8ce6f0))
* **coiling:** 📚 document transform-based parameter estimation ([7a07815](https://github.com/noshita/ktch/commit/7a078155cb2e4a2fd384fa552a8134c8295fc262))
* **coiling:** 📚 tighten growing-tube surface estimator docstring ([4156810](https://github.com/noshita/ktch/commit/415681007dc04f58035c59c31cdd9945b05ca86d))
* **harmonic:** 📚 document coefficient registration API ([362052f](https://github.com/noshita/ktch/commit/362052fe4b4d384e854cce74bb76e7d31e80c3ec))


### Continuous Integration

* 👷 bump workflow actions and add lint permissions ([b317eed](https://github.com/noshita/ktch/commit/b317eedf8801c9f6c189f2e54e69e9cee3ed1c2a))
* 👷 enforce ruff via pre-commit and a CI lint gate ([98026f9](https://github.com/noshita/ktch/commit/98026f963f9628ea3531c88a53d240dc739738cf))

## [0.10.0](https://github.com/noshita/ktch/compare/v0.9.1...v0.10.0) (2026-06-26)


### Features

* **coiling:** ✨ add parameter–arc-length conversions ([22fec14](https://github.com/noshita/ktch/commit/22fec148d51c229e2048a3b1099cb54241c1ebd3))
* **coiling:** ✨ add Raup's model and growing tube model ([c36f43a](https://github.com/noshita/ktch/commit/c36f43ac4f20cc1296c507487875fb0f2b556b18))
* **harmonic:** ✨ add shared registration core for moment alignment ([43858d0](https://github.com/noshita/ktch/commit/43858d05a8294d6941d5c3a1f9c4fb82fd0bc6d7))
* **harmonic:** ✨ add shared registration core for moment alignment ([0445542](https://github.com/noshita/ktch/commit/04455422605b081cf35a45a06778b43a932eff11))
* **harmonic:** ✨ add similarity registration to DHA ([36888ec](https://github.com/noshita/ktch/commit/36888ec431c74f30144c2af6d47922074878afb4))
* **harmonic:** ✨ add similarity registration to EFA ([758aa73](https://github.com/noshita/ktch/commit/758aa738e3b86ad27165a04f6cdaa18dbb342fe6))
* **harmonic:** ✨ add similarity registration to SPHARM ([bad7cb4](https://github.com/noshita/ktch/commit/bad7cb46d95ebabf831568d78c4811ac6bf656e4))
* **harmonic:** ✨ generalize EFA/SPHARM/DHA to n-D codomain ([78054b2](https://github.com/noshita/ktch/commit/78054b2353b949d9af385802d9b3a4da32612a71))
* **io:** ✨ validate TPS structure with an opt-out strict mode ([0120a67](https://github.com/noshita/ktch/commit/0120a6755f502762aadcb7e91ffe5684e64eae7f))


### Bug Fixes

* **coiling:** 🐛 warn when a model conversion does not converge ([84307d4](https://github.com/noshita/ktch/commit/84307d4ed0b1994471109b4d5e4595e919cf19a5))
* **io:** 🐛 harden file parsers and validate inputs ([0c0a44d](https://github.com/noshita/ktch/commit/0c0a44d2dc2a73cae4d74ad1ada49a1395f52f4e))


### Documentation

* **coiling:** 📚 add API reference and README entry ([9498f06](https://github.com/noshita/ktch/commit/9498f0687c4e4a4d42b2248e28bead4a0e0fa581))
* **coiling:** 📚 add explanation and tutorials for coiling module ([23b1cf2](https://github.com/noshita/ktch/commit/23b1cf2e21302232684e0ba6f62e2f0403f5b351))
* **harmonic:** 📚 document n-D codomain support ([3006449](https://github.com/noshita/ktch/commit/30064492b0df9da2cf305e3b40caedd9063577c6))
* **harmonic:** 📚 set registration=None in DHA/SPHARM tutorials ([7b9f316](https://github.com/noshita/ktch/commit/7b9f316f88d73d9a85e36022b328f9243122ecc5))


### Miscellaneous Chores

* 🔧 ignore E402 in plot tests ([d4fc786](https://github.com/noshita/ktch/commit/d4fc78674c02a6ae944929e8659481900d5af9d1))
* 🔧 update locked dependencies ([6fd5f2b](https://github.com/noshita/ktch/commit/6fd5f2b8177026a8a6101696a1369eae36a56528))
* release 0.10.0 ([824097e](https://github.com/noshita/ktch/commit/824097e27b900f8ce177ba18c1b0bf489bb2ec49))


### Code Refactoring

* **landmark:** ♻️ make unfinished transformers explicit placeholders ([b71d86c](https://github.com/noshita/ktch/commit/b71d86cec2c5452bbafa18c6f43084c0dd9855b8))


### Continuous Integration

* 🔧 limit Dependabot uv updates to security only ([fcd6bb2](https://github.com/noshita/ktch/commit/fcd6bb2c724d753f201144e6d10c7e916ec86c74))

## [0.9.1](https://github.com/noshita/ktch/compare/v0.9.0...v0.9.1) (2026-06-23)


### Features

* ✨  add danshaku SPHARM coef as bundled example ([3f026e0](https://github.com/noshita/ktch/commit/3f026e09fd8f3967c1a344f0b73b8f1f5dbfa068))
* ✨ configuration_plot ([81e0f4b](https://github.com/noshita/ktch/commit/81e0f4bd6d2d9156b4e808850e7d2dd7073e0393))
* ✨ configuration_plot ([abb22a4](https://github.com/noshita/ktch/commit/abb22a40bcbad66cd42a91b93a951de8cbd754b3))
* **datasets:** ✨ add fetch() for bundled and remote example data files ([b104890](https://github.com/noshita/ktch/commit/b10489095638a69a46a9f5b2539d67d4a2556963))
* **io,harmonic:** ✨ consolidate converters, add SPHARM-PDM bridge, convert SHA to real SH ([294a73d](https://github.com/noshita/ktch/commit/294a73dc1330bffcc751e7078a458a0801b13b7a))
* **io,harmonic:** consolidate converters, add SPHARM-PDM bridge, convert SHA to real SH ([c2cd8ec](https://github.com/noshita/ktch/commit/c2cd8ecccc1adf5e0baa6818bc4b88372a94e845))


### Bug Fixes

* **ci:** 🐛  serialize jupyter-cache init for the parallel doc build ([67a224e](https://github.com/noshita/ktch/commit/67a224e901bc27cb79de6495e56d225d723f0df6))
* **ci:** 🐛 install doc deps from pyproject and pin ipykernel&lt;7 ([b8014ea](https://github.com/noshita/ktch/commit/b8014ea7788e0b0f4151d5a1df871c09e50b4ae9))
* **harmonic:** 🐛 correct axis layout in SHA inverse_transform ([fb24bf4](https://github.com/noshita/ktch/commit/fb24bf41c68b924955543852001e06c92424e709))
* **harmonic:** 🐛 truncate coefficients when l_max &lt; n_harmonics in SHA inverse_transform ([44fc535](https://github.com/noshita/ktch/commit/44fc5352b91c0afe03008cda4a1b952bd1386c49))
* **plot:** 🐛 anchor morphospace insets to parent ax via inset_axes ([1f4a142](https://github.com/noshita/ktch/commit/1f4a142f0a1ed4255f01bb9f6cbd4a20519078dd))
* **plot:** 🐛 keep morphospace scatter on top of inset shapes ([9720361](https://github.com/noshita/ktch/commit/9720361bfcc827e5990d1590e45f6a2d70941e0c))


### Documentation

* 📚 add io module explanation and update API reference ([849e0e1](https://github.com/noshita/ktch/commit/849e0e1abc50beb280945c76ac31ebda2f24e7d1))
* 📚 add module and parameter naming conventions ([03bdae2](https://github.com/noshita/ktch/commit/03bdae2ba738a57969c3449affeff86773be25ea))
* 📚 document 2D landmark digitization ([7e49ff2](https://github.com/noshita/ktch/commit/7e49ff237451cbecfb40108efc1c8eb9a71f6091))
* 📚 fix docstring reST/line-length and orphan doc/CONTRIBUTING ([b72fd96](https://github.com/noshita/ktch/commit/b72fd96c98329ea29536e53eed0d291d4e5fa8c7))
* 📚 remove unused cell in GPA tutorial ([d8a5625](https://github.com/noshita/ktch/commit/d8a562564b85aa91ec3c732f39bc8275b5240a06))
* 📚 rewrite load_spharm how-to and drop SHA reshape workaround ([3e0097e](https://github.com/noshita/ktch/commit/3e0097ebb38ab9553e332ddabc3c66215727b65e))
* 📚 update API reference and how-to guide for fetch, load_surface_leaf_bending ([b4ace8c](https://github.com/noshita/ktch/commit/b4ace8cf96e565089959df87b794767ae34c5473))
* 📚 update Pipeline and cross-validation how-to guides for EFA ([68e9088](https://github.com/noshita/ktch/commit/68e90888f7412c0e94928d08ed052ee2a7a29f4d))
* 📚 use fetch() in tutorials, document examples in MAINTAINING.md ([5e21da3](https://github.com/noshita/ktch/commit/5e21da3d5b5802a6b09e3e1fc0cdc5abdaad97f8))
* 📚 use sentence case for headings ([5389686](https://github.com/noshita/ktch/commit/53896868bf1fba5e464681060cb3256e1d410fc0))
* **plot:** 📚 document morphospace_plot performance and n_jobs ([6785060](https://github.com/noshita/ktch/commit/6785060d36aba34fb76d6c4223dca9ecd065c633))
* **plot:** 📚 merge Performance section into Notes ([6eaa6c1](https://github.com/noshita/ktch/commit/6eaa6c12a67701a88c7b045a456aa3080507da28))


### Miscellaneous Chores

* 🔧 bump versions of Actions ([2455694](https://github.com/noshita/ktch/commit/2455694a869693436002e2a1b47bce34b7120c52))
* 🔧 bump versions of Actions ([f26eb60](https://github.com/noshita/ktch/commit/f26eb60ee1238be4854eac5e3e3d684f9be46cbd))
* 🔧 remove unused requirements.txt (dead conda-build artifact) ([f6202cb](https://github.com/noshita/ktch/commit/f6202cb9a482a0001b15700270e2a98edaeae5df))
* 🔧 update locked dependencies ([f382abb](https://github.com/noshita/ktch/commit/f382abbc41f29949e305eb9bb09ef799a4ec387c))


### Code Refactoring

* **datasets:** ♻️ clean up datasets API (exception types, docstrings, deprecated stubs) ([0f0ee3a](https://github.com/noshita/ktch/commit/0f0ee3aeb59fa5af8558bb7f87bfc844460b2545))
* **harmonic:** ♻️ add sklearn API and Pipeline tests for EFA, consolidate redundant tests ([b3a528a](https://github.com/noshita/ktch/commit/b3a528a7b6d2b7780a75ef2848478c01fdea8a64))
* **scripts:** ♻️ extend update_registry for examples, improve TOML validation ([cc31754](https://github.com/noshita/ktch/commit/cc3175483c1033bbf829f967c360d9e1dc5198bc))

## [0.9.0](https://github.com/noshita/ktch/compare/v0.8.1...v0.9.0) (2026-03-24)


### ⚠ BREAKING CHANGES

* **io:** ✨ return dataclass from read_chc and read_tps
* 

### Features

* ✨  add component_std parameter and improve API consistency ([a7c6ad5](https://github.com/noshita/ktch/commit/a7c6ad5fbc3a58199170883e612450bbd08b2101))
* ✨ add DiskHarmonicAnalysis class ([5847f60](https://github.com/noshita/ktch/commit/5847f60bed6b17badce7ef6c890b352f8b5797ad))
* ✨ add private OFF file parser for mesh datasets ([eb1aa5a](https://github.com/noshita/ktch/commit/eb1aa5aa7d66851e2c3aa6a32e671d42aa880699))
* ✨ add surface_leaf_bending dataset ([88b830e](https://github.com/noshita/ktch/commit/88b830e41e3143cef68c49d54125762241de36bc))
* ✨ area-based normalization of 2D EFA ([13e8f7f](https://github.com/noshita/ktch/commit/13e8f7f7f06ba4d11370e9b1115b56ebf7a90cec)), closes [#138](https://github.com/noshita/ktch/issues/138)
* ✨ confidence_ellipse_plot and convex_hull_plot ([722153f](https://github.com/noshita/ktch/commit/722153f191233cc4e071809153599ec470dbc392))
* **io:** ✨ add I/O for .nef file ([294bf3d](https://github.com/noshita/ktch/commit/294bf3d0cabba645e94854f5686e2da6802b5e7f))
* **io:** ✨ add MorphoData protocol and standardize data containers ([85f82d2](https://github.com/noshita/ktch/commit/85f82d21e440258e1d986e72391cd9822155c54d))
* **io:** ✨ return dataclass from read_chc and read_tps ([3d18190](https://github.com/noshita/ktch/commit/3d18190f874031bef59289466d0e0440c6a0e6ed))
* remove deprecated APIs and require NumPy&gt;=2.0, pandas&gt;=3.0 for v0.9 ([d6dc2c2](https://github.com/noshita/ktch/commit/d6dc2c2b36d59e19c36d54090cfb40be33c4aea6))


### Bug Fixes

* 🐛  TPS grid bounding box ([b9780c3](https://github.com/noshita/ktch/commit/b9780c3e65925ad139d66c694b11644dde1ff654))
* 🐛 add input validation and improve error messages ([df39891](https://github.com/noshita/ktch/commit/df39891aa9126ba5cf18d3e0b2f0f5863b23011e))
* 🐛 degeneration when area_per_pixel = 0 ([561179d](https://github.com/noshita/ktch/commit/561179d9fb96c33c975adc36d97bd47bc0ea1c98))
* 🐛 fix ChainCodeData monkey-patch and __all__ recursion bug ([d9f1e25](https://github.com/noshita/ktch/commit/d9f1e25bb2caddf7dbc9c64c2ea80624de837997))
* 🐛 fix float equality in pole detection and dataclass semantics ([4ed8441](https://github.com/noshita/ktch/commit/4ed844109d860f927755c965b8c8abcf6eaa3ba3))
* 🐛 I/O validation ([eb42f2f](https://github.com/noshita/ktch/commit/eb42f2f38f762c036560d52dd947dcd23dd6782a))
* 🐛 improve numerical robustness, input validation, and convergence safety ([5f7a0be](https://github.com/noshita/ktch/commit/5f7a0bed2361e56472b228000c7195cf5f7aa0de))
* **docs:** 🐛 add stable version fallback and update release procedure ([f6d1210](https://github.com/noshita/ktch/commit/f6d12103e76c71e797512dfb5c1af274e9724577))
* **docs:** 🐛 fix SEO issues preventing Google Search Console indexing ([275d625](https://github.com/noshita/ktch/commit/275d625dbd260b6c7c218b15cd9b8be648e89a9e))


### Documentation

* 📚  reorganize development documentation ([c9db6c3](https://github.com/noshita/ktch/commit/c9db6c352437a4382e6ce11c239284df45df68a8))
* 📚 add Disk Harmonic Analysis tutorial ([ac51a30](https://github.com/noshita/ktch/commit/ac51a305d85fd5c88fe983dc16d691ba773b87c0))
* 📚 exclude low-value pages from sitemap and add noindex ([8e1558c](https://github.com/noshita/ktch/commit/8e1558cc86d034303f22e605652b1d8b6a2fcd4d))
* 📚 improve how-to for visualization ([4445f9d](https://github.com/noshita/ktch/commit/4445f9d12b02f2325a03c2110e4a2c8dc3d76cf5))
* 📚 update CONTRIBUTING.md ([cb49c26](https://github.com/noshita/ktch/commit/cb49c26c3fe5021b657fa3d58489c9d3a81364a0))
* 📚 update versions.json for v0.8.1 ([579a7b4](https://github.com/noshita/ktch/commit/579a7b492f2ba40cf038261ccf225069fdb9f061))


### Miscellaneous Chores

* 🔧  improve CI ([6a84182](https://github.com/noshita/ktch/commit/6a841823337b3bd98304be934431bd6a6a69c9e1))
* 🔧 improve verbose output and migrate tests to default_rng ([bbb84b9](https://github.com/noshita/ktch/commit/bbb84b91158c733003073f45676288209ef8196d))
* 🔧 raise numpy lower bound from 1.23 to 1.26 ([3f0588f](https://github.com/noshita/ktch/commit/3f0588f6461330bc74421fcff890fdf886c06304))
* 🔧 releasing ([7368293](https://github.com/noshita/ktch/commit/7368293a8f5e3adb08fef7f83052c1e0a68b4cbc))
* 🔧 update requirements.txt ([c4103ff](https://github.com/noshita/ktch/commit/c4103ff764a0d4d44cd1765ff3e37f54c0a42ab2))
* **ci:** 🔧 add Disable notebook execution cache in documentation.yaml ([ffb64a9](https://github.com/noshita/ktch/commit/ffb64a9dcef2def8075a19ac7ba4379003cafa9e))
* **deps-dev:** bump sphinx-autobuild from 2024.10.3 to 2025.8.25 ([475d42a](https://github.com/noshita/ktch/commit/475d42a376eacbf5dd4021ab71e5c2f47cc89d6a))
* **deps-dev:** bump sphinx-autobuild from 2024.10.3 to 2025.8.25 ([5699637](https://github.com/noshita/ktch/commit/569963736e0ed7d06c1e0c938e5632ef0bf57219))
* **deps:** bump joblib from 1.5.2 to 1.5.3 ([4ccf1dc](https://github.com/noshita/ktch/commit/4ccf1dc45108d5ddc76888fc1347bfd285ebef49))
* **deps:** bump joblib from 1.5.2 to 1.5.3 ([91f2b82](https://github.com/noshita/ktch/commit/91f2b8272ae5b602acc292ed53f82b1a212e48fc))
* **deps:** bump tornado from 6.5.4 to 6.5.5 ([10544c2](https://github.com/noshita/ktch/commit/10544c264bd2655d3a7d7f568126b5e3fc90d37d))
* **deps:** bump tornado from 6.5.4 to 6.5.5 ([dbbe90c](https://github.com/noshita/ktch/commit/dbbe90c4ae68ced4b1413698d3edf5636205d856))
* **deps:** bump tzdata from 2025.2 to 2025.3 ([97865f4](https://github.com/noshita/ktch/commit/97865f44ba6a24447d83c2abf51138d7145ee929))
* **deps:** bump tzdata from 2025.2 to 2025.3 ([7040aa3](https://github.com/noshita/ktch/commit/7040aa38c1a8dc43327c1fab095267c839bc090a))


### Code Refactoring

* ♻️  remove redundant degenerate guard from 3D EFA ([e206357](https://github.com/noshita/ktch/commit/e2063571d0f090012ef22aeda01fd46cad1984dc))
* ♻️ remove dead code and extract named constants ([64f2acc](https://github.com/noshita/ktch/commit/64f2acc2861e146d6e1b3351481248f90102be40))
* **io:** ♻️ improve chain code I/O ([75336a9](https://github.com/noshita/ktch/commit/75336a9769fa5deb7ae0fb9bf93ed26fe46fde41))

## [0.8.1](https://github.com/noshita/ktch/compare/v0.8.0...v0.8.1) (2026-03-10)


### Features

* **datasets:** ✨ use 0-based specimen_id and return 3D arrays ([06c5ba6](https://github.com/noshita/ktch/commit/06c5ba66b1d1244da11d77f6f7fda70cf15dfcbe))


### Reverts

* restore versions.json to 0.8.0 before release ([2203c39](https://github.com/noshita/ktch/commit/2203c39aabfbd2b892c44cce150f8396d36f4326))


### Documentation

* update versions.json for v0.8.1 release ([0475f81](https://github.com/noshita/ktch/commit/0475f81d209516aa80fd62cc8d09312085f740b4))


### Miscellaneous Chores

* 🔧 update pyproject.toml metadata, sdist excludes, and lint config ([e04acc0](https://github.com/noshita/ktch/commit/e04acc0aab5fbd42bf46161929af3f98947e1909))


### Code Refactoring

* ♻️ remove unused imports detected by ruff F401 ([e29d452](https://github.com/noshita/ktch/commit/e29d4526efa2d0417efb9880dfc844e2650a2ae5))


### Continuous Integration

* harden and modernize GitHub Actions workflows ([a1611bf](https://github.com/noshita/ktch/commit/a1611bf07e856dc65b7a28f07226e3b24a4387f7))

## [0.8.0](https://github.com/noshita/ktch/compare/v0.7.2...v0.8.0) (2026-03-10)


### Features

* **plot:** ✨add shape_variation_plot and morphospace_plot ([9b37e1d](https://github.com/noshita/ktch/commit/9b37e1d5a8f93c62e137a072ead9d091c82a7fa2))


### Bug Fixes

* 🐛 remove plot_shapes_along_pcs from tests ([a9e389e](https://github.com/noshita/ktch/commit/a9e389e1122d624a1eaeccf2b274093d48057ebd))
* 🐛 rename to _elliptic_fourier_analysis.py ([7328832](https://github.com/noshita/ktch/commit/7328832253398c5b41148c8c804bf0ef8ada2722))
* 🐛 return_orientation_scale requires norm=True ([0a231d8](https://github.com/noshita/ktch/commit/0a231d800d1df8a1f2df93d0f591c47ba313a95e))
* **harmonic:** 🐛 fix inverse_transform return type and add set_output to SHA ([0f66d6a](https://github.com/noshita/ktch/commit/0f66d6adc9dcb9fa8bd7ac79a0940df29a2073fd))
* **io:** harden TPS write/read for semilandmarks ([c7c7678](https://github.com/noshita/ktch/commit/c7c76783783fe93dcfe788b5173ea9a40e93b550))
* **landmark:** 🐛 improve sklearn API compliance in GPA ([cf6bcdb](https://github.com/noshita/ktch/commit/cf6bcdb7f2dbed4244c252ffe895fe6fac5fdc2d)), closes [#104](https://github.com/noshita/ktch/issues/104)


### Documentation

* 📚  update tutorials to current API and use morphospace_plot ([2977783](https://github.com/noshita/ktch/commit/2977783bb40e82d0b3626a6456344ef23dadf891))
* **harmonic,io:** 📚 improve docstrings and extract tolerance constants ([a957540](https://github.com/noshita/ktch/commit/a957540d85f58b580fef84536a6f19f6af503636)), closes [#115](https://github.com/noshita/ktch/issues/115) [#118](https://github.com/noshita/ktch/issues/118)
* **plot:** 📚 add visualization API design docs and how-to guides ([45e6d48](https://github.com/noshita/ktch/commit/45e6d481e674e1e071a9516594de2a400e451462))
* update versions.json for v0.8.0 release ([372e561](https://github.com/noshita/ktch/commit/372e56173b22f27fae29defa847c219d36c81424))


### Miscellaneous Chores

* 🔧 clean up test directories ([f9897ea](https://github.com/noshita/ktch/commit/f9897ea15c15916590a5121043410e9707cabe89))
* 🔧 enable ruff pydocstyle (D) rules with incremental adoption ([8b0227e](https://github.com/noshita/ktch/commit/8b0227ee3e7e8dd49acc95336fe805337be1fc15))
* 🔧 remove bottle dataset ([839b595](https://github.com/noshita/ktch/commit/839b595538c67cfa005560008712bdd32246a0ea))
* 🔧 remove update_versions_json.py script ([1ef2f4c](https://github.com/noshita/ktch/commit/1ef2f4cb125a47ac3be8301852caef13f6f3a02e))
* **harmonic:** 🔧 add robustness tests and fix edge-case bugs in EFA/SHA ([1cdec79](https://github.com/noshita/ktch/commit/1cdec7990edeab3b03a9057177ce6e9aa14bd424)), closes [#117](https://github.com/noshita/ktch/issues/117)


### Code Refactoring

* ♻️  rename module files to PEP 8 snake_case ([f8a367e](https://github.com/noshita/ktch/commit/f8a367e1385a69d516fe9a566ee4243c3656408d)), closes [#116](https://github.com/noshita/ktch/issues/116)
* ♻️ move validations from __init__ into transform following scikit-learn convention ([bb2ed26](https://github.com/noshita/ktch/commit/bb2ed26d8ee04b3dafcebb7dc1d2c44ef7e23611))
* **harmonic:** ♻  align EFA/SHA API with scikit-learn transformer contract ([4080f00](https://github.com/noshita/ktch/commit/4080f001e87b4315a6c202a3776364136da14681))
* **harmonic:** ♻️ improve EFA/SHA sklearn compliance ([6942834](https://github.com/noshita/ktch/commit/6942834bb1d8dc5065b9d24cbba7fcd4fcd9ca8e))
* **harmonic:** ♻️ remove duplicate parts in 2D/3D transform in EFA ([b15f195](https://github.com/noshita/ktch/commit/b15f195fd45d674ccd926372d7b9956d814ebb2d)), closes [#114](https://github.com/noshita/ktch/issues/114)
* **landmark:** ♻️  align GPA with scikit-learn estimator contract ([72d8a8b](https://github.com/noshita/ktch/commit/72d8a8bcace92d424a7dd221bd0da549a60cd4be))
* **landmark:** ♻️ remove _slide_semilandmarks function ([3f387a2](https://github.com/noshita/ktch/commit/3f387a2e374add1e0b847d3fabe0d408d3373baa))

## [0.7.2](https://github.com/noshita/ktch/compare/v0.7.1...v0.7.2) (2026-02-20)


### Features

* ✨ update image_passiflora_leaves dataset ([9aae743](https://github.com/noshita/ktch/commit/9aae74366066b24b234202297376cad43d35a342))


### Bug Fixes

* 🐛 fix ReDoS vulnerability in TPS CURVES regex (code-scanning[#14](https://github.com/noshita/ktch/issues/14)) ([a913d89](https://github.com/noshita/ktch/commit/a913d89ff026a9cca5e8d4125dd6d88c4d14d654))


### Documentation

* 📚 dump version ([0aea7ec](https://github.com/noshita/ktch/commit/0aea7ec9b9f4fe0a7a56c42d68e982c3ee852184))
* 📚 update image_passiflora_leaves dataset ([71ce0d3](https://github.com/noshita/ktch/commit/71ce0d3de296d9baa7321131f249ae5a2af1caee))


### Miscellaneous Chores

* 🔧 remove obsolete Poetry-era and conda-related config ([8e72be4](https://github.com/noshita/ktch/commit/8e72be47ea7237819f49d2b0bfe523c939644c52))

## [0.7.1](https://github.com/noshita/ktch/compare/v0.7.0...v0.7.1) (2026-02-19)


### Features

* ✨ lazy import in plot module ([94de8cc](https://github.com/noshita/ktch/commit/94de8cc6c3b2f1c4704047ccc400d34accf9a851))


### Bug Fixes

* 🐛 .release-please-manifest.json ([ab0e443](https://github.com/noshita/ktch/commit/ab0e443e38358ce44c55603070baec7f51b7e9ee))
* 🐛 release-please workflow ([6c751a9](https://github.com/noshita/ktch/commit/6c751a96c3590dd8390b2aec38b1c7d800baf16f))
* 🐛 setup-uv ([31e1b51](https://github.com/noshita/ktch/commit/31e1b51e4e3c0f51e25a6591f53951c6c87f7b38))
* 🐛 sphinx multiversion switcher ([93e1ef3](https://github.com/noshita/ktch/commit/93e1ef369404db9035cb467c199c65698145134b))


### Performance Improvements

* ⚡️ doc build ([2281da7](https://github.com/noshita/ktch/commit/2281da7578d70fcfbe63419e876383897a199826))


### Documentation

* 📚 add guidelines for optional dependencies ([b7628f3](https://github.com/noshita/ktch/commit/b7628f3e62fde9ec394217884cfb250f3d765dda))


### Miscellaneous Chores

* 🔧 change trigger for documentation build ([57f0321](https://github.com/noshita/ktch/commit/57f0321ddde15ea77cd715deb0615f297c6ba692))
* 🔧 scipy &gt;= 1.15 ([0ef8844](https://github.com/noshita/ktch/commit/0ef8844e167059d9f8d4d8f1868c0dc3da888133))
* 🔧 script for doc versions ([641fc97](https://github.com/noshita/ktch/commit/641fc97dd2b02ec9daeba40ef227810dd4273732))
* 🔧 update doc versions ([8b18c47](https://github.com/noshita/ktch/commit/8b18c4797d67630cb000bc54477214794174e1c9))


### Code Refactoring

* ♻️ datasets module ([4b09555](https://github.com/noshita/ktch/commit/4b09555b448feb152f979e4b49b47476294f566f))

## [0.7.0](https://github.com/noshita/ktch/compare/v0.6.1...v0.7.0) (2026-02-12)


### Features

* ✨  add registry update script via R2 manifest.json ([b9d63bc](https://github.com/noshita/ktch/commit/b9d63bcf59121c109097f2e4b950aa3638bd16e1))
* ✨ add new dataset: outline_leaf_bending ([25d9d30](https://github.com/noshita/ktch/commit/25d9d308952ffbc7c0273c9b1b78428fab07ea8f))
* ✨ add normalization with semi-major axis for 3D EFA ([6b3440f](https://github.com/noshita/ktch/commit/6b3440f4a98175fc2b456e70d524d73d01bd92a4))
* ✨ add Passiflora leaf image dataset ([f75cb0c](https://github.com/noshita/ktch/commit/f75cb0c97b5425a84e765000cc04c662f8deb5c1))
* ✨ datasets trilobite cephala ([1ce07aa](https://github.com/noshita/ktch/commit/1ce07aa46134f64c914719c3034417e8be2f7899))
* ✨ n_jobs for GPA ([679dcd2](https://github.com/noshita/ktch/commit/679dcd2954929bbfa5baed55b10ee0bcc17ae3a0))
* ✨ Normalization for 3D EFA ([59ada8f](https://github.com/noshita/ktch/commit/59ada8fde44775e9b4722425b7027afae2d264e7))
* ✨ semilandmark analysis ([a5e6076](https://github.com/noshita/ktch/commit/a5e6076104e5b24529e52a356f8345946d16b973))
* ✨ tutorial for outline extraction ([3bfe708](https://github.com/noshita/ktch/commit/3bfe7084de0f083d2db09c30e8563d950a11a2d1))


### Bug Fixes

* 🐛 add jupytext for v0.6.1 build ([8e7cff2](https://github.com/noshita/ktch/commit/8e7cff25bd3ba5726a2d9949279a55f95fb28b7b))
* 🐛 add jupytext for v0.6.1 build ([932a9ab](https://github.com/noshita/ktch/commit/932a9ab7bc6c29472c900ae2d33660a8b75ad5d8))
* 🐛 add path traversal validation for zip extraction ([01010c4](https://github.com/noshita/ktch/commit/01010c435990252538c2f1ee5a273bf64caaf528))
* 🐛 add version_match logging ([8e7cff2](https://github.com/noshita/ktch/commit/8e7cff25bd3ba5726a2d9949279a55f95fb28b7b))
* 🐛 add version_match logging ([932a9ab](https://github.com/noshita/ktch/commit/932a9ab7bc6c29472c900ae2d33660a8b75ad5d8))
* 🐛 doc ([96ff2c8](https://github.com/noshita/ktch/commit/96ff2c80be52a3d0f58840b684dedb02511eb56d))
* 🐛 remove duplicate data and update metadata and tps data ([c979e80](https://github.com/noshita/ktch/commit/c979e80568de71a360912543929b39166423f22d))
* 🐛 replace exec() with ast-based parsing in update_registry ([abe1973](https://github.com/noshita/ktch/commit/abe1973bcb1b39c03a210634e1ca562e140b8648))
* 🐛 sphinx-multiversion and switcher ([932a9ab](https://github.com/noshita/ktch/commit/932a9ab7bc6c29472c900ae2d33660a8b75ad5d8))
* 🐛 test-codecov.yml ([1bafb2b](https://github.com/noshita/ktch/commit/1bafb2b8b2cc61e8bc92d70a6f5731517aedb237))
* 🐛 tip coordinates in outline_leaf_bending dataset ([f5a7996](https://github.com/noshita/ktch/commit/f5a7996a470bffbc94eaa90e8443794a44f83860))
* 🐛 typo ([1fb2811](https://github.com/noshita/ktch/commit/1fb281108d0a3249adf93db46f033abbfb376d3f))
* 🐛 use sphinx-multiversion on GitHub for env variable ([8e7cff2](https://github.com/noshita/ktch/commit/8e7cff25bd3ba5726a2d9949279a55f95fb28b7b))
* 🐛 use sphinx-multiversion on GitHub for env variable ([932a9ab](https://github.com/noshita/ktch/commit/932a9ab7bc6c29472c900ae2d33660a8b75ad5d8))
* 🐛 version switcher, redirect to stable ([8e7cff2](https://github.com/noshita/ktch/commit/8e7cff25bd3ba5726a2d9949279a55f95fb28b7b))
* 🐛 version switcher, redirect to stable ([932a9ab](https://github.com/noshita/ktch/commit/932a9ab7bc6c29472c900ae2d33660a8b75ad5d8))
* 🐛 version_match ([8e7cff2](https://github.com/noshita/ktch/commit/8e7cff25bd3ba5726a2d9949279a55f95fb28b7b))
* 🐛 version_match ([932a9ab](https://github.com/noshita/ktch/commit/932a9ab7bc6c29472c900ae2d33660a8b75ad5d8))


### Performance Improvements

* ⚡️ enable parallel read (and execute) ([8f1f1ff](https://github.com/noshita/ktch/commit/8f1f1ff176d0c9f30651e60e94fe8d5616de5f8e))


### Documentation

* 📚  move 2D outline registration guide from tutorials to how-to ([cdb1ad3](https://github.com/noshita/ktch/commit/cdb1ad3c4c353d6d5bfd8dc4fa62d16c89088aca))
* 📚 drop doc of v0.6.1 ([5cdb7aa](https://github.com/noshita/ktch/commit/5cdb7aafcae3dfa15af26e66091d8c76f77b6725))
* 📚 redesign documentation with Diátaxis framework and multi-version support ([#108](https://github.com/noshita/ktch/issues/108)) ([7bc8465](https://github.com/noshita/ktch/commit/7bc8465737cc2109a7a61a3607a701435d324ea4))
* 📚 refactor configuration_plot, use vtp files for spharm ([0db89a8](https://github.com/noshita/ktch/commit/0db89a86e0d2633ad6e666543aacb7116003d4d5))
* 📚 reorganize contributing guides and migrate liccheck to licensecheck ([d475742](https://github.com/noshita/ktch/commit/d47574262b451f5e3aeede32a5fd9aabf9116b2e))
* 📚 sitemap ([19a1932](https://github.com/noshita/ktch/commit/19a1932c4a0e482b6e552526dcc709691a249111))
* 📚 Update README.md ([d0d43eb](https://github.com/noshita/ktch/commit/d0d43eb446ad6dd92e1e104d4d82d3fbbce475bd))
* 📚 update tutorial for 3D EFA to cover morphospace reconstruction ([d63fcb3](https://github.com/noshita/ktch/commit/d63fcb3b0395169a92173e64d91c076e2c186602))


### Miscellaneous Chores

* release 0.7.0 ([e9c2476](https://github.com/noshita/ktch/commit/e9c2476ef3790c6afd687052fb39841644c74292))

## [0.6.1](https://github.com/noshita/ktch/compare/v0.6.0...v0.6.1) (2025-12-08)


### Bug Fixes

* 🐛 rename _tps to _kriging ([94089f8](https://github.com/noshita/ktch/commit/94089f83f70a0dc745ff9e8491c083d006d89b9d))


### Documentation

* 📚 update api, notebooks ([63ab4ac](https://github.com/noshita/ktch/commit/63ab4ac3b31ffcdc398406ed0686a520d19943bc))


### Miscellaneous Chores

* release 0.6.1 ([4cb985a](https://github.com/noshita/ktch/commit/4cb985a61221ff510a0af9b867f9823f79e733fe))

## [0.6.0](https://github.com/noshita/ktch/compare/v0.5.0...v0.6.0) (2025-12-04)


### Features

* ✨ add  option to  2D ([6032557](https://github.com/noshita/ktch/commit/6032557d1cce9fc9d06854a54111d6a27353f8ad))
* ✨ Add chain code file I/O functionality ([61905e0](https://github.com/noshita/ktch/commit/61905e00b554785ca1290739971c40ad3bed1dee))
* ✨ Add coordinate conversion functions to ChainCodeData class ([5384d02](https://github.com/noshita/ktch/commit/5384d02aa0170e7ba12f1f4955a963a08076532b))
* ✨ add n_jobs to EllipticFourierAnalysis class ([5db88e5](https://github.com/noshita/ktch/commit/5db88e58cd25f0721962c2991371fdc48bce55ab))
* ✨ add n_jobs to EllipticFourierAnalysis class ([321193a](https://github.com/noshita/ktch/commit/321193aad7770f8958b6261da1be475d8406f497))
* ✨ add plot module ([4f01f3e](https://github.com/noshita/ktch/commit/4f01f3ec439966cc8a8cc61d554093f378154ee0))
* ✨ SphericalHarmonicAnalysis class ([7103a16](https://github.com/noshita/ktch/commit/7103a16f341391f7bc8c389a3ec6473de69ec2ec))
* ✨ Update chain code format to use simplified sample name format ([38a4be4](https://github.com/noshita/ktch/commit/38a4be486ec5007c51baced185d084ef3b6d2cbe))
* ✨ Update chain code implementation to validate direction codes (0-7) ([2242ecc](https://github.com/noshita/ktch/commit/2242ecc6d7938fa5cd97e822bf7b45aee3bdc6e4))
* Add comprehensive input validation and error handling ([e5b7725](https://github.com/noshita/ktch/commit/e5b7725dd75c536ae4156076b81fa7f404e13ed4))
* Add type hints and improve documentation for SPHARM-PDM module ([fc47215](https://github.com/noshita/ktch/commit/fc472150ac0c896a9c2aa8cf72fadd9888ea380b))


### Bug Fixes

* _cvt_spharm_coef_SPHARMPDM_to_list ([5122e8b](https://github.com/noshita/ktch/commit/5122e8b83516cb8198c49ea514a7014cbb360b51))
* 🐛 Add n_samples definition in write_chc function ([7944293](https://github.com/noshita/ktch/commit/7944293f455a05ff4b8dafc623e7c916040c0b5c))
* 🐛 add seaborn for test-codecov ([5972268](https://github.com/noshita/ktch/commit/5972268df9966eeddecafa8a656e31a355639a50))
* 🐛 change outline to harmonic ([65bc786](https://github.com/noshita/ktch/commit/65bc786040631d533873c54802ea6322104f579b))
* 🐛 Fix chain_code property in ChainCodeData class ([7632cbf](https://github.com/noshita/ktch/commit/7632cbf3bf31c6792fbf624dfc84c7fdba5dfca6))
* 🐛 Fix handling of 1D arrays in write_chc function ([a51136e](https://github.com/noshita/ktch/commit/a51136e7fc815f5a3e02b5ed3489ad7656e0c370))
* 🐛 notebook for spharm ([36e17dd](https://github.com/noshita/ktch/commit/36e17ddcb31a561332357f5571b7eda32d6718fb))
* 🐛 notebook for spharm ([c4f26cd](https://github.com/noshita/ktch/commit/c4f26cd02a5eb95d7502ec8f194ad709bab73c06))
* 🐛 Optimize regex patterns and add test for CURVES functionality ([0537c4f](https://github.com/noshita/ktch/commit/0537c4f1c681f52a68e6c9bab4328ab6164402ba))
* 🐛 Optimize regex patterns to avoid catastrophic backtracking ([ee76958](https://github.com/noshita/ktch/commit/ee76958f8eabcd25f4c8e4d0a2734440760eb8ec))
* 🐛 Pass validate parameter to ChainCodeData constructor ([53f100e](https://github.com/noshita/ktch/commit/53f100ef71ba43c577e4f3d114b781ead779431a))
* 🐛 release-please config files ([a231c32](https://github.com/noshita/ktch/commit/a231c32fb686ac6f7ee91682d4147c2085ccbd6f))
* 🐛 remove unused Class ([f506f2a](https://github.com/noshita/ktch/commit/f506f2ac51533f378cd8cda336a38f3ae9916191))
* 🐛 remove unused import ([a2bbb6a](https://github.com/noshita/ktch/commit/a2bbb6a528a95cc5663614d0c8fc88fcdbee101a))
* 🐛 scale X before iterations ([82f4a16](https://github.com/noshita/ktch/commit/82f4a1622b7aeae1d36fca77ef48e0e70bf7360e))
* 🐛 tests for io of SPHARM-PDM ([543c1e9](https://github.com/noshita/ktch/commit/543c1e98464bbd541beb42e7b9965e66fa10251b))


### Performance Improvements

* Optimize coefficient parsing and conversion logic ([3ae8db3](https://github.com/noshita/ktch/commit/3ae8db3281e30defc2ce1a4d0389dbfc33716d64))


### Documentation

* 📚 add api, docstring, and notebook for spharm ([da7a9d9](https://github.com/noshita/ktch/commit/da7a9d910b7a3dcc30cb02de0fa185b5b0d5e064))
* 📚 fix 3D plots using Plotly, add myst-nb config ([c891b03](https://github.com/noshita/ktch/commit/c891b0360343b9ac49b741064a8a7d1cfe51cf76))
* 📚 update api for chc, spharmpdm ([719ef46](https://github.com/noshita/ktch/commit/719ef460fe5500276a50460909db33e776d1a6b0))
* 📚 update notebook for spharm ([a3c5738](https://github.com/noshita/ktch/commit/a3c57386c65d4092e47ba3e66ad5c136d06e1da4))

## [0.5.0](https://github.com/noshita/ktch/compare/v0.4.3...v0.5.0) (2025-02-07)


### Features

* ✨ add example notebook of 3D EFA ([8f8ead2](https://github.com/noshita/ktch/commit/8f8ead20d27fbe86e7c49ff7e1fe8ff1e2f72838))


### Bug Fixes

* 🐛 github actions test-codecov.yml ([30e31b1](https://github.com/noshita/ktch/commit/30e31b1498fc7b4a01e21938fd433e02b0c6ed6b))
* 🐛 paths filter ([3dbf322](https://github.com/noshita/ktch/commit/3dbf3229b5db6d4e425662622ebf4f0b17bfcbe2))


### Documentation

* 📚 reorganize documentations ([ff4ec55](https://github.com/noshita/ktch/commit/ff4ec5546582b11e0f48c396df2a9fc8df2c3b6c))

## [0.4.3](https://github.com/noshita/ktch/compare/v0.4.2...v0.4.3) (2025-02-06)


### Features

* ✨ add 3D EFA ([4d74c92](https://github.com/noshita/ktch/commit/4d74c92949e030703918c26c2c5de7c7f5074d6d))
* ✨ add auto-approve for owener ([a38fb05](https://github.com/noshita/ktch/commit/a38fb05db971cd2e62ba03f938ccd81ac0b19d69))


### Bug Fixes

* 🐛 actions/setup-python ([d06a63e](https://github.com/noshita/ktch/commit/d06a63e8fc558f66d3dcce14393bddbe32b7372e))
* 🐛 github actions filters ([43aa28c](https://github.com/noshita/ktch/commit/43aa28cb75cfeb2791a376b6ad43859167015ac7))
* 🐛 pull_request ([19ad8c7](https://github.com/noshita/ktch/commit/19ad8c757bfd67016ad0ca08fbf165ca79f0264d))


### Miscellaneous Chores

* 🔧  v0.4.3 ([7e07f19](https://github.com/noshita/ktch/commit/7e07f199dfad803844867e6e06def27efbd2a795))
* 🔧 update requirements.txt ([a43ec5f](https://github.com/noshita/ktch/commit/a43ec5f7ec020c338cb04bf87c8f22020c081f60))

## [0.4.2](https://github.com/noshita/ktch/compare/v0.4.1...v0.4.2) (2024-06-09)


### Bug Fixes

* 🐛  inefficient regular expression ([a2d04a2](https://github.com/noshita/ktch/commit/a2d04a2de7bbf204e289e2c2e4cdf75b0a59565f))
* 🐛 actions/setup-python ([d06a63e](https://github.com/noshita/ktch/commit/d06a63e8fc558f66d3dcce14393bddbe32b7372e))
* 🐛 install jupytext ([b938cb1](https://github.com/noshita/ktch/commit/b938cb1e52a77191069538942caeb71f46c07c1f))
* 🐛 invalid escape sequence ([394464d](https://github.com/noshita/ktch/commit/394464d84c1ec0da8fd50c12bd4a93c80afbe31c))


### Documentation

* 📚 introduce jupytext and remove .ipynb files ([d8b38b9](https://github.com/noshita/ktch/commit/d8b38b9a11408da1fd464a0f2c7b268688c23350))
* 📚 introduce jupytext and remove .ipynb files ([0d6dd70](https://github.com/noshita/ktch/commit/0d6dd705a53a52495e15e945612b4185ffd2b0a5))


### Miscellaneous Chores

* 🔧 update requirements.txt ([a43ec5f](https://github.com/noshita/ktch/commit/a43ec5f7ec020c338cb04bf87c8f22020c081f60))
* release 0.4.1 ([cc1c2a6](https://github.com/noshita/ktch/commit/cc1c2a62aeaebf444b14e05285378e6de8463860))

## [0.4.1](https://github.com/noshita/ktch/compare/v0.4.1...v0.4.1) (2024-03-12)


### Bug Fixes

* 🐛  inefficient regular expression ([a2d04a2](https://github.com/noshita/ktch/commit/a2d04a2de7bbf204e289e2c2e4cdf75b0a59565f))
* 🐛 install jupytext ([b938cb1](https://github.com/noshita/ktch/commit/b938cb1e52a77191069538942caeb71f46c07c1f))
* 🐛 invalid escape sequence ([394464d](https://github.com/noshita/ktch/commit/394464d84c1ec0da8fd50c12bd4a93c80afbe31c))


### Documentation

* 📚 introduce jupytext and remove .ipynb files ([d8b38b9](https://github.com/noshita/ktch/commit/d8b38b9a11408da1fd464a0f2c7b268688c23350))
* 📚 introduce jupytext and remove .ipynb files ([0d6dd70](https://github.com/noshita/ktch/commit/0d6dd705a53a52495e15e945612b4185ffd2b0a5))


### Miscellaneous Chores

* release 0.4.1 ([cc1c2a6](https://github.com/noshita/ktch/commit/cc1c2a62aeaebf444b14e05285378e6de8463860))

## [0.3.3](https://github.com/noshita/ktch/compare/v0.3.2...v0.3.3) (2024-03-10)


### Features

* ✨ add to doc ([25317da](https://github.com/noshita/ktch/commit/25317da0805b13316e767a563460c597da2066a9))
* ✨ add tps transformation grid ([ae87df5](https://github.com/noshita/ktch/commit/ae87df55d6f9590ac11f1be94ab493c647f71980))
* ✨ add tps transformation grid ([d295a4f](https://github.com/noshita/ktch/commit/d295a4fbc1629475b1fb4f85a569e4b178704f75))
* ✨ thin-plate spline ([09f8c4a](https://github.com/noshita/ktch/commit/09f8c4a4c7cd6061e8a55939b9cb1801386267ca))

## [0.3.1](https://github.com/noshita/ktch/compare/v0.3.0...v0.3.1) (2024-02-08)


### Bug Fixes

* 🐛 phase shift ([25450bc](https://github.com/noshita/ktch/commit/25450bc4f112f0f81e9ba34d4d832275302320be))
* 🐛 phaseshift ([25450bc](https://github.com/noshita/ktch/commit/25450bc4f112f0f81e9ba34d4d832275302320be))
* 🐛 phaseshift ([25450bc](https://github.com/noshita/ktch/commit/25450bc4f112f0f81e9ba34d4d832275302320be))
* 🐛 setter of SPHARMCoefficients class ([ee12ce2](https://github.com/noshita/ktch/commit/ee12ce2e62243c48ac657b322f62fb9fe0ee4231))


### Documentation

* 📚 add robots.txt ([ff2aeda](https://github.com/noshita/ktch/commit/ff2aedaf031ca032dac0b8daf40c170a40cb1b3a))
* 📚 add sitemap ([8ea64cf](https://github.com/noshita/ktch/commit/8ea64cffe07cac0f3a11734b7c94eaec511e60e1))
* 📚 doc ([ceb1ee3](https://github.com/noshita/ktch/commit/ceb1ee310ce9b00f13b836592ea73a39074b43a9))
* 📚 update autodoc ([ba2c2d6](https://github.com/noshita/ktch/commit/ba2c2d6cc66325fbbf6758a5ad260f1c723fb116))
* 📚 update doc config ([72f6df7](https://github.com/noshita/ktch/commit/72f6df73d8d7ce97644382a6b26e22eefbb00c39))
* 📚 update favicon ([54b6cec](https://github.com/noshita/ktch/commit/54b6cec17a9ac894ebcabfde7514722b4c046712))
* 📚 update favicon ([54b6cec](https://github.com/noshita/ktch/commit/54b6cec17a9ac894ebcabfde7514722b4c046712))
* 📚 update favicon ([54b6cec](https://github.com/noshita/ktch/commit/54b6cec17a9ac894ebcabfde7514722b4c046712))
