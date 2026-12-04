# PP-DocLayoutV4

Document layout detection model for identifying page elements.
It predicts the same element classes as [PP-DocLayoutV3](pp_doclayoutv3.md), but with quadrilateral regions, which are converted to their enclosing bounding boxes.

- **Supported Runtimes**: ONNX Runtime, OpenCV, Transformers
- **Original model source**: https://huggingface.co/PaddlePaddle/PP-DocLayoutV4

This model is provided as a Docling plugin for being part of a complete document parsing pipeline.
Check our documentation on [usage with Docling](../usage/docling.md).
