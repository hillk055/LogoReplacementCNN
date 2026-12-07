# Dataset collection and split policy

Run `python collect_dataset.py` to download the initial seed images and produce
40 page-style variations per source mark (28 train, 6 validation, 6 test). This
starter set contains two KBR identities (current blue and historical red) and
five non-KBR engineering-company logos.

The classifier expects cropped logo images in `data/{train,val,test}/{kbr,not_kbr}/`.
Use distinct source documents or source domains across splits. Never put crops or
augmentations of the same source document in multiple splits. Include the logo
inside varied document backgrounds, sizes, colors, compression, partial occlusion,
and both raster and vector-rendered forms; include hard negatives with similar
blue/red wordmarks and symbols. The held-out test set should be representative of
the DOCX/XLSX logos you expect to process.

## Starting source list

Use these as references for initial canonical KBR examples; verify permission for
your intended use and record provenance in `data/manifest.csv`. Do not commit downloaded
third-party imagery unless its license permits redistribution.

* Current blue KBR logo and brand description: [KBR new brand announcement](https://www.kbr.com/en/insights-news/press-release/kbr-debuts-new-look-reflect-todays-dynamic-modern-kbr)
* Current logo image used on KBR careers site: [KBR logo graphic](https://assets.phenompeople.com/CareerConnectResources/pp/KIVKBRUS/social/1200x630-1660219993542.jpg)
* Historical red KBR mark reference: [Stocklight historical logo image](https://logo.stocklight.com/NYSE/KBR_original.png)
* The old red lettering is a legacy mark and materially differs from the 2019 blue identity; label both as `kbr`.

The starter downloader uses Bechtel, Fluor, AECOM, Worley, and Halliburton as
similar-looking negative examples. Expand it with other sectors and dissimilar
wordmarks. Use the original
owner's site or a source that clearly states reuse terms. Log each image, class,
source URL, retrieval date, source-document identity, and license/permission in
`manifest.csv`. A logo collage is not a suitable source because its grid and other
logos create shortcuts for the classifier.

Official negative-class logo references include [Bechtel's logo announcement](https://www.bechtel.com/bechtel-125/),
[Fluor's corporate logo download page](https://newsroom.fluor.com/multimedia/default.aspx),
[Jacobs' company overview](https://www.jacobs.com/about/company-overview), and
[AECOM's official site](https://aecom.com/). These pages establish suitable hard
negative identities, but do not automatically grant permission to redistribute
their imagery; use only where your intended training and model distribution are
permitted.

The provided random-variant split supports an end-to-end training smoke test, but
it is **not an independent-source test**: variants of each source logo appear in
all three splits. Its metrics will overestimate generalization and must not be
presented as production performance. For a valid benchmark, collect independent
KBR appearances from different documents/domains, then split by source document
before augmentation.

Recommended minimum for a useful first model: hundreds of independent logo
appearances per class, with at least 20% held out by source document/domain. Two
canonical logo files alone are not sufficient for a meaningful model or full test.
