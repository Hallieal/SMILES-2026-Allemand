import re

import torch
import torch.nn as nn
import torchvision.models as models


CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock", "cloud",
    "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur", "dolphin", "elephant",
    "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree",
    "motorcycle", "mountain", "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter",
    "palm_tree", "pear", "pickup_truck", "pine_tree", "plain", "plate", "poppy",
    "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea",
    "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone",
    "television", "tiger", "tractor", "train", "trout", "tulip", "turtle", "wardrobe",
    "whale", "willow_tree", "wolf", "woman", "worm",
]


# These are just hand-written matches from CIFAR100 names to ImageNet labels.
# I kept the list conservative because a bad copied row is worse than a small
# random row.
WORDS = {
    "apple": ("apple",),
    "aquarium_fish": ("goldfish", "tench", "sturgeon", "gar", "lionfish", "puffer"),
    "baby": ("crib", "diaper", "teddy"),
    "bear": ("bear",),
    "beaver": ("beaver",),
    "bed": ("bed", "quilt"),
    "bee": ("bee",),
    "beetle": ("beetle", "ladybug"),
    "bicycle": ("bicycle", "mountain bike", "tricycle"),
    "bottle": ("bottle",),
    "bowl": ("bowl",),
    "boy": ("jersey", "soccer ball", "suit"),
    "bridge": ("bridge", "viaduct"),
    "bus": ("bus", "minibus", "trolleybus"),
    "butterfly": ("butterfly", "monarch"),
    "camel": ("camel",),
    "can": ("can", "pop bottle"),
    "castle": ("castle", "palace"),
    "caterpillar": ("caterpillar",),
    "cattle": ("ox", "water buffalo", "bison", "cow"),
    "chair": ("chair", "throne", "rocking chair"),
    "chimpanzee": ("chimpanzee", "chimp"),
    "clock": ("clock", "watch"),
    "cloud": ("cloud", "sky"),
    "cockroach": ("cockroach",),
    "couch": ("couch", "sofa", "studio couch"),
    "crab": ("crab",),
    "crocodile": ("crocodile", "alligator"),
    "cup": ("cup", "mug", "goblet"),
    "dinosaur": ("triceratops",),
    "dolphin": ("dolphin",),
    "elephant": ("elephant",),
    "flatfish": ("flatfish", "stingray", "ray"),
    "forest": ("forest", "woodland", "lakeside"),
    "fox": ("fox",),
    "girl": ("miniskirt", "gown", "bonnet"),
    "hamster": ("hamster",),
    "house": ("house", "mobile home", "boathouse"),
    "kangaroo": ("kangaroo",),
    "keyboard": ("computer keyboard", "keyboard"),
    "lamp": ("lamp", "lampshade"),
    "lawn_mower": ("lawn mower",),
    "leopard": ("leopard",),
    "lion": ("lion",),
    "lizard": ("lizard", "iguana", "agama", "gecko", "chameleon"),
    "lobster": ("lobster",),
    "man": ("suit", "Windsor tie", "bow tie"),
    "maple_tree": ("maple",),
    "motorcycle": ("motorcycle", "moped", "motor scooter"),
    "mountain": ("mountain", "alp", "volcano"),
    "mouse": ("mouse",),
    "mushroom": ("mushroom", "agaric"),
    "oak_tree": ("oak",),
    "orange": ("orange",),
    "orchid": ("orchid",),
    "otter": ("otter",),
    "palm_tree": ("palm",),
    "pear": ("pear",),
    "pickup_truck": ("pickup", "truck"),
    "pine_tree": ("pine",),
    "plain": ("valley", "meadow", "field"),
    "plate": ("plate",),
    "poppy": ("poppy",),
    "porcupine": ("porcupine",),
    "possum": ("opossum", "possum"),
    "rabbit": ("rabbit", "hare"),
    "raccoon": ("raccoon",),
    "ray": ("ray", "stingray", "electric ray"),
    "road": ("street sign", "traffic light", "highway"),
    "rocket": ("missile", "projectile", "space shuttle"),
    "rose": ("rose",),
    "sea": ("seashore", "lakeside", "coral reef"),
    "seal": ("seal", "sea lion"),
    "shark": ("shark",),
    "shrew": ("shrew",),
    "skunk": ("skunk",),
    "skyscraper": ("skyscraper",),
    "snail": ("snail",),
    "snake": ("snake", "cobra", "python", "viper"),
    "spider": ("spider", "tarantula"),
    "squirrel": ("squirrel",),
    "streetcar": ("streetcar", "tram", "trolleybus"),
    "sunflower": ("sunflower",),
    "sweet_pepper": ("bell pepper", "pepper"),
    "table": ("table", "desk", "dining table"),
    "tank": ("tank",),
    "telephone": ("telephone", "cellular telephone"),
    "television": ("television", "screen", "monitor"),
    "tiger": ("tiger",),
    "tractor": ("tractor",),
    "train": ("train", "locomotive", "passenger car"),
    "trout": ("trout",),
    "tulip": ("tulip",),
    "turtle": ("turtle", "terrapin"),
    "wardrobe": ("wardrobe", "closet", "cabinet"),
    "whale": ("whale",),
    "willow_tree": ("willow",),
    "wolf": ("wolf",),
    "woman": ("gown", "miniskirt", "lipstick", "hair spray"),
    "worm": ("worm",),
}


def _clean(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _find(labels, words):
    labels2 = [_clean(x) for x in labels]
    found = []
    for w in words:
        w = _clean(w)
        for i, label in enumerate(labels2):
            if w and w in label:
                found.append(i)
    return list(dict.fromkeys(found))


def _small_random(layer: nn.Linear) -> None:
    nn.init.orthogonal_(layer.weight)
    layer.weight.data.mul_(0.20)
    nn.init.zeros_(layer.bias)


def init_last_layer(layer: nn.Linear) -> None:
    _small_random(layer)

    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        imagenet = models.resnet18(weights=weights)
        labels = weights.meta["categories"]
        w = imagenet.fc.weight.detach().to(layer.weight.device, layer.weight.dtype)
    except Exception:
        # Offline run / missing weights. Then the fallback init is still usable.
        return

    with torch.no_grad():
        for out_i, name in enumerate(CIFAR100_CLASSES):
            matched = _find(labels, WORDS.get(name, (name,)))
            if not matched:
                continue

            idx = torch.tensor(matched, device=layer.weight.device)
            layer.weight[out_i].copy_(w.index_select(0, idx).mean(0))

        # I do not copy ImageNet bias: CIFAR100 is balanced, ImageNet priors are not.
        layer.bias.zero_()
