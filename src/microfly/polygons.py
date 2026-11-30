"""凸多边形柱的公共几何：训练距离、离线查询和渲染网格同源。"""

import numpy as np
import torch


def prism_distance(points, dimensions):
    """dimensions=[高度,x0,y0,...]；点与几何前缀支持广播，顶点按逆时针排列。"""
    height = dimensions[..., 0]
    vertices = dimensions[..., 1:].unflatten(-1, (-1, 2))
    edges = vertices.roll(-1, -2) - vertices
    relative = points[..., None, :2] - vertices
    fraction = (relative * edges).sum(-1) / edges.square().sum(-1)
    nearest = relative - fraction.clamp(0, 1)[..., None] * edges
    unsigned = torch.linalg.vector_norm(nearest, dim=-1).amin(-1)
    cross = edges[..., 0] * relative[..., 1] - edges[..., 1] * relative[..., 0]
    planar = torch.where((cross >= 0).all(-1), -unsigned, unsigned)
    delta = torch.stack((planar, points[..., 2].abs() - height / 2), -1)
    return torch.linalg.vector_norm(delta.clamp_min(0), dim=-1) + delta.amax(-1).clamp_max(0)


def prism_mesh(dimensions):
    """凸柱底面、顶面与侧面三角化；顶点不重复，面朝向外侧。"""
    height, *coordinates = dimensions
    polygon = np.asarray(coordinates, dtype=float).reshape(-1, 2)
    count = len(polygon)
    vertices = np.concatenate([np.column_stack((polygon, np.full(count, z)))
                               for z in (-height / 2, height / 2)])
    faces = []
    for index in range(1, count - 1):
        faces.extend(((0, index + 1, index), (count, count + index, count + index + 1)))
    for index in range(count):
        following = (index + 1) % count
        faces.extend(((index, following, following + count), (index, following + count, index + count)))
    return vertices, np.asarray(faces)


def write_prism_stl(path, dimensions):
    vertices, faces = prism_mesh(dimensions)
    with path.open("w", encoding="ascii") as stream:
        stream.write("solid prism\n")
        for face in faces:
            triangle = vertices[face]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            normal /= np.linalg.norm(normal)
            stream.write("facet normal " + " ".join(map(str, normal)) + "\nouter loop\n")
            for point in triangle:
                stream.write("vertex " + " ".join(map(str, point)) + "\n")
            stream.write("endloop\nendfacet\n")
        stream.write("endsolid prism\n")
