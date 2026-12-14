# Rebuild the CyNGS manual

Use Node.js 22+ and the [CyDoc v0.2.0 checkout](https://github.com/MrMybal/CyDoc/tree/v0.2.0). Run `npm ci` and `npm run build` inside that checkout. With CyDoc and CyNGS side by side, run these commands from `CyNGS/.CyDocBuild`.

```sh
node ../../CyDoc/tools/cli.mjs build cydoc.config.json
node ../../CyDoc/tools/cli.mjs check cydoc.config.json
```

Both commands write the export. Change the English page first, increment its revision and update the French translation and sourceRevision together. Keep IDs, anchors and media IDs identical. The PNG files are lossless conversions of the PPM images from `cyngs-bench`. Check the image comparisons and links in both languages by opening `../Documentation/Documentation.html` locally. Distribute the complete `Documentation` directory.
