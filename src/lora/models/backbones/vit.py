import timm
from src.common.models.backbones.base import BaseBackbone


class ViT(BaseBackbone):
    name = "vit_b16_in21k"

    def __init__(
        self,
        in_shape=(3, 224, 224),
        model_name="vit_base_patch16_224.orig_in21k",
        pretrained=True,
    ):
        super(ViT, self).__init__(in_shape)

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,   # remove classifier head
        )

    def forward(self, x):
        """
        [param] x: (n, c, h, w)
        [return] features: (n, output_dim)
        """
        return self.model(x)