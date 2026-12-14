# SynCount8K

**A Synthetic Dataset for Count-Consistent Text-to-Image Generation**

Shuntaro Tokuda and Yusuke Matsui<br>
The University of Tokyo<br>
[Data4VFM Workshop at WACV 2027](https://data4vfm-wacv2027workshop.github.io/)

[Project page](https://lions4737.github.io/SynCount8K/)

![SDXL and SDXL with LoRA trained on SynCount8K, compared on five prompts with different object counts](docs/static/images/teaser.webp)

SynCount8K contains 8,000 image–text pairs covering 20 object categories and counts from 2 to 9. We manually verified each count and selected 50 examples for every category and count. We use this dataset to fine-tune text-to-image models with LoRA.

## Website

The project page lives in [docs](docs). Open [docs/index.html](docs/index.html) in a browser to preview it locally.

## Credits

The website design adapts the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template) by Eliahu Horwitz, based on [Nerfies](https://nerfies.github.io/). The design is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes include the image galleries, interactive comparisons and results table.

[Bulma](docs/static/css/LICENSE.txt) and [Inter](docs/static/fonts/OFL.txt) retain their respective licenses.
