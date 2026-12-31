"""Doors 1 to 4: it arrives, it scares you, it gets good all at once, and you swap jobs."""
from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)


class Sparks(Door):
    """I see sparks of AGI in your eyes: a sparkler burns out, but its reflection doesn't."""
    n, span = 1, (3.5, 12.25)
    whip_in = swing = 0
    look = dict(ev=0.1)

    def leaf_angle(self, b):
        """The first door opens like the last one: a crack on the first downbeat, then slowly, all the way."""
        return 10 * smooth(ramp(b, -.2, .9)) + 118 * smooth(ramp(b, 1.0, 3.4))

    def set(self, s, n):
        Room(s, back=plaster("#3d2a3f", "#2c1f33"), floor=wood("#8a5c36", "#5b3a20"), parent=n)
        crate = wood("#c79a62", "#8d6236", axis=0, rough=0.62, coat=0)
        for y in (0.75, 2.15):
            s.add(box(11.2, 1.25, 0.35, 0.05), wood("#5d3a22", "#35200f", rough=0.62, coat=0), T(2.0, y, -1.5), n)
        for x in (-3.3, 7.3):
            s.add(box(0.9, 3.0, 0.42, 0.05), crate, T(x, 1.5, -1.38), n)
            s.add(box(0.35, 2.9, 5.5, 0.05), wood("#c79a62", "#8d6236", axis=2, rough=.62, coat=0), T(x, 1.45, -4.3), n)
        g = np.random.default_rng(1)
        straw = []
        for i in range(1500):
            x, z = g.uniform(-3.0, 7.0), g.uniform(-6.6, -1.75)
            y = 2.35 + 0.35 * math.sin(x * 1.3) + g.uniform(-.35, .3) - 0.5 * math.exp(-((x - 2.4) ** 2 + (z + 4) ** 2) / 4)
            m = T(x, y, z) @ R("y", g.uniform(0, 360)) @ R("z", g.uniform(60, 120)) @ S(1, g.uniform(.6, 1.3), 1)
            if (m @ (0, 1.7, 0, 1))[0] > -3.4 or (m @ (0, 1.7, 0, 1))[2] < -5.0:  # none in Peg's face
                straw.append(m)
        s.cloud(capsule(0.028, 1.7, 6), mat("#d9b566", 0.6), straw, n, np.array([[v, v * .97, v * .9] for v in g.uniform(.65, 1.15, len(straw))]))
        self.nut = Nutcracker(s, T(2.4, -2.64, -3.93), n, 1.2, base=False)  # as big as fits under the ceiling, plume and all
        self.peg = Peg(s, T(-5.0, 0, -2.6) @ R("y", 24), n, scale=1.12)
        # sparkler
        self.wand = self.peg.arms[1].node()
        s.add(cyl(0.03, 2.3, 0.0, seg=8), steel(), parent=self.wand)
        self.tip = self.wand.node(T(0, 2.3, 0))
        self.ember = s.add(sphere(0.09, 12), glow("#fff0c8", 90, camera_only=True), parent=self.tip)
        self.rays = s.cloud(capsule(0.012, 1.0, 5), glow("#ffd48a", 60, camera_only=True), np.repeat(np.eye(4)[None], 90, 0), self.tip)
        self.lamp = s.bulb((0, 0, 0), 3.4, "#ffd9a0", 0.10, self.tip, hidden=True)
        s.panel((-6.5, 8.7, 1.5), (1, 3, -4), 5, 3, 0.75, "#ffcf9c", n)
        s.panel((7.6, 8.4, -8.5), (2.5, 5, -4), 3, 2, 1.5, "#86a4ff", n)
        w = L(1)
        self.caps = [Caption(s, w[:5], (2.05, 0.62, -1.02), 1.5, 9.3, "pop", leave=9.95, parent=n),
                     Caption(s, w[5:], (2.0, 2.79, -1.42), 1.9, 10.4, "pop", parent=n)]

    def play(self, s, b):
        t = twos(b)
        burn = 1 - ramp(t, 8.8, 10.2)
        self.peg.pose(head=(24 + 3 * math.sin(t * 1.5), -16, 0), arms=((14, 30), (10, 110 + 5 * math.sin(t * 5))), at=self.peg.place)
        way = mix(np.array((.47, .84, .28)), np.array((-.12, 1.0, -.05)), smooth(ramp(t, 9.2, 9.9)))  # over the crate, then up: the next words need the room
        held = np.array((0, -1.18, .05))
        self.wand.m = along(held, held + np.linalg.solve((self.peg.root.m @ self.peg.body.m @ self.peg.arms[1].m)[:3, :3], way))
        g = np.random.default_rng(int((b + 9) * 24))
        ms = []
        for i in range(90):
            d = g.normal(size=3)
            d /= np.linalg.norm(d)
            r = g.uniform(0.05, 1.0) ** 0.7 * 1.3
            ms.append(along(d * r, d * (r + 1)) @ S(1, g.uniform(.12, .42), 1) if g.random() < burn else np.diag([0, 0, 0, 1.0]))
        self.rays.m = np.array(ms)
        self.lamp.power = 3.4 * burn * (0.8 + 0.4 * g.random())
        self.ember.emit = burn
        k = ramp(t, 7.5, 11.0)
        self.nut.pose(jaw=0.1 + 0.1 * smooth(k), head=(-24 + 12 * smooth(ramp(t, 9.5, 11)), 6, 0), spark=k ** 2 * (0.9 + 0.1 * math.sin(b * 11)) * 1.2, look=(-14 * (1 - k), 0))
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 8.0, 11.6))
        return dict(pos=mix((0, 4.9, 20.5), (2.0, 5.3, 12.2), z), target=mix((0, 4.35, -3), (2.2, 4.55, -3.0), z), fov=25.5, focus=mix((2, 4.5, -2.4), (2.4, 5.0, -2.3), z), aperture=0.16)


class Circuits(Door):
    """Your circuits make me nervous: its back is open and full of tangled Christmas lights."""
    n, span = 2, (12.25, 20.2)

    def set(self, s, n):
        Room(s, back=paint("#27485a", wear=0.2), floor=wood("#7d5333", "#50331c"), parent=n)
        self.nut = Nutcracker(s, T(3.7, 0, -4.4) @ R("y", 180), n, 0.86)
        b = self.nut.body
        s.add(box(1.75, 1.95, 0.12, 0.04), mat("#120d0c", 0.8), T(0, 3.5, -1.04), b)
        s.add(box(1.7, 1.9, 0.14, 0.05), paint(RED, wear=0.6, axis=1), T(-1.55, 3.5, -1.75) @ R("y", -62), b)
        for x, y, r in ((-0.45, 3.9, .42), (0.42, 3.2, .5), (0.25, 4.15, .26)):
            k = 12
            teeth = Polygon([((r + (0.07 if i % 4 < 2 else 0)) * math.cos(TAU * i / (4 * k)), (r + (0.07 if i % 4 < 2 else 0)) * math.sin(TAU * i / (4 * k))) for i in range(4 * k)])
            s.add(extrude(teeth.difference(Polygon([(0.1 * math.cos(a), .1 * math.sin(a)) for a in np.linspace(0, TAU, 12)])), 0.1, 0.02), brass(), T(x, y, -1.12), b)
        # the tangle
        g = np.random.default_rng(7)
        cols = ("#ff5a3c", "#ffb03a", "#58d68d", "#4fb3ff", "#ff7ad1")
        busy = ((-.9, -3.4, 1.34, -1, 5), (-4.9, -4.6, 2.0, -1, 2.7), (3.7, -4.4, 1.7, -1, .5), (3.7, -4.4, 1.3, .5, 2.7))  # Peg, the toy box, the nutcracker's stand and legs
        self.sets = []
        for q in range(5):
            p = [(3.4 + g.uniform(-.5, .5), 3.0 + g.uniform(-.4, .5), -3.5)]
            x = 3.4 + g.uniform(-1, 1)
            for i in range(11):
                x += g.uniform(-2.6, 2.1) - 0.35
                x = clamp(x, -7.2, 7.2)
                p.append((x, 0.22 + (0.0 if i > 1 else 1.4 - i * .7) + abs(g.normal()) * 0.55 * (i % 3 == 0), g.uniform(-4.4, -1.9)))
            self.sets.append(string_lights(s, around(p, busy), 17, 0.15, (cols[q],), n, 14, drop=0.05))
        self.lamps = [s.bulb((x, 1.1, -2.6), 0.0, c, 0.2, n, hidden=True) for x, c in ((-5, cols[0]), (-2, cols[1]), (0.6, cols[2]), (3.4, cols[3]), (6, cols[4]))]
        self.heart = s.bulb((3.4, 3.4, -3.0), 1.6, "#ffb35c", 0.3, n, hidden=True)
        self.peg = Peg(s, T(-0.9, 0, -3.4) @ R("y", 42), n, scale=1.0)
        plug = self.peg.arms[1].node(T(0, -1.2, 0) @ R("x", 60))
        s.add(join(cyl(0.24, 0.5, 0.06, 0.18), box(0.07, 0.4, 0.05, 0.01).at(T(-.1, .68, 0)), box(0.07, 0.4, 0.05, 0.01).at(T(.1, .68, 0))), plastic("#ece4d2"), parent=plug)
        # jack in the box, already open. The words ride the spring.
        self.jack = n.node(T(-4.9, 0, -4.6) @ R("y", 18))
        for a in range(4):
            s.add(box(2.6, 2.6, 0.16, 0.04), paint(("#d99a2b", RED)[a % 2], wear=0.5), R("y", 90 * a) @ T(0, 1.3, 1.25), self.jack)
        self.lid = self.jack.node(T(0, 2.6, -1.3))
        s.add(box(2.7, 0.16, 2.7, 0.04), paint(RED, wear=0.6), T(0, 0.08, 1.3), self.lid)
        self.coil = [s.add(torus(0.55, 0.05, 28, 8), steel(), parent=self.jack) for _ in range(15)]
        self.top = self.jack.node()
        w = L(2)
        self.rail = n.node()
        s.add(tube([(-6.9, 7.75, -3.2), (1.7, 7.75, -3.2)], 0.05, 8), brass(), parent=self.rail)
        for x in (-6.0, 0.8):
            s.add(cyl(0.02, 3.0, 0, seg=6), cloth("#c9b485"), T(x, 7.75, -3.2), self.rail)
        self.caps = [Caption(s, w[:2], (-2.6, 6.0, -3.2), 1.75, 8.6, "flip", leave=14.0, parent=self.rail, pole=1.75),
                     Caption(s, w[2:5], (-2.6, 6.15, -3.2), 1.75, 8.6, "flip", leave=16.45, parent=self.rail, pole=1.6)]
        self.joke = [Caption(s, w[5:6], (0.6, 1.45, 0.3), 1.45, 9.5, "none", parent=self.top, turn=R("y", -18)),
                     Caption(s, w[6:], (2.4, 0.0, 0.3), 1.75, 8.6, "none", parent=self.top, turn=R("y", -18))]
        s.panel((-5, 8.7, 2.0), (0, 2, -3), 6, 3, 1.5, "#ffd9ad", n)

    def play(self, s, b):
        t = twos(b)
        beatn = int(math.floor(t * 2))
        for q, bulbs in enumerate(self.sets):
            on = 1.0 if (beatn + q) % 3 != 0 else 0.12
            for x in bulbs:
                x.emit = on
            self.lamps[q].power = 0.55 * on
        self.heart.power = 1.2 + 0.7 * math.sin(t * 6.3) ** 2
        shiver = 1.0 if 14.8 < t < 17 else 0.35
        self.peg.pose(head=(30 + 5 * shiver * math.sin(t * 31), -10, 4 * shiver * math.sin(t * 27)), arms=((18, 50 + 6 * math.sin(t * 29)), (14, 74 + 8 * shiver * math.sin(t * 33))), lean=1.6 * shiver * math.sin(t * 30), at=self.peg.place)
        self.nut.pose(head=(18 * math.sin(t * 0.8), 0, 0), arms=((6, 0), (6, 0)))
        pop = spring(t - 16.3, 0.9, 1.5)
        self.lid.m = T(0, 2.6, -1.3) @ R("x", -112 * clamp(spring(t - 16.2, 1.2, 4)))
        hgt = 0.4 + 2.5 * pop
        for i, c in enumerate(self.coil):
            f = i / (len(self.coil) - 1)
            c.m = T(0.35 * math.sin(f * 2.2) * math.sin(t * 5) * f, 0.3 + hgt * f + 1.4 * f, 0) @ R("x", 12)
            c.show = t > 16.2
        self.top.m = T(0.35 * math.sin(2.2) * math.sin(t * 5), 1.75 + hgt, 0) @ R("z", 5 * math.sin(t * 5))
        self.top.show = t > 16.25
        self.rail.m = T(0, 3.2 * into(ramp(b, 16.05, 16.4), 2), 0)
        for c in self.caps:
            c.frame(b)
        for c in self.joke:
            c.frame(b)
            for node, x, hit, _, _ in c.parts:
                node.m = T(x) @ S(max(1e-3, back(ramp(t, hit - 0.2, hit + 0.2), 2)))
        if 15.0 <= t < 16.5:  # nervous letters
            for i, (node, *_) in enumerate(self.caps[1].parts):
                node.m = node.m @ T(0.05 * math.sin(t * 37 + i * 2), 0.04 * math.sin(t * 41 + i), 0) @ R("z", 3 * math.sin(t * 35 + i * 1.7))
        k = smooth(ramp(b, 12.3, 20.2))
        z = smooth(ramp(b, 16.1, 16.9))
        return dict(pos=mix(mix((1.2, 4.5, 19.6), (0.6, 4.4, 18.8), k), (-1.3, 4.9, 17.4), z), target=mix((0.3, 4.0, -3), (-1.1, 4.4, -3), z), fov=25.5, focus=mix((1, 3, -2.2), (-3, 5, -4.0), z), aperture=0.12)


class Loss(Door):
    """A sudden drop in your training loss: a toy train on a track shaped like the curve."""
    n, span = 3, (20.2, 28.15)
    slices = 3

    def set(self, s, n):
        def chart(d, w, h, im):
            for i in range(1, 32):
                d.line([(w * i / 32, 0), (w * i / 32, h)], fill=(90, 130, 150, 90 if i % 4 else 170), width=3 if i % 4 else 5)
            for i in range(1, 18):
                d.line([(0, h * i / 18), (w, h * i / 18)], fill=(90, 130, 150, 90 if i % 4 else 170), width=3 if i % 4 else 5)
            f = pil_font(h * 0.05)
            d.text((w * 0.965, h * 0.93), "steps", font=f, fill=(60, 80, 95, 255), anchor="rm")
            d.text((w * 0.80, h * 0.20), "loss", font=pil_font(h * 0.09), fill=(60, 80, 95, 255), anchor="mm")
        Room(s, back=paper("#e9e2cf"), floor=wood("#a5744a", "#6f4727"), sides=paint("#5b8794", wear=0.3), parent=n)
        s.print(art(17, 10, chart, 70), 17, 10, T(0, 4.5, -9.97), n, base="#e9e2cf")
        pts = [(-14, 5.0, -5), (-9, 4.95, -5), (-7.2, 5.25, -5), (-5.6, 4.65, -5), (-4.0, 5.05, -5), (-2.4, 4.5, -5), (-0.8, 4.75, -5), (0.55, 4.65, -5), (1.35, 4.2, -4.95), (1.65, 3.2, -4.8), (1.8, 2.1, -4.6),
               (2.2, 1.1, -4.35), (3.2, 0.68, -4.1), (4.8, 0.58, -3.9), (6.6, 0.55, -3.8), (9, 0.55, -3.8), (15, 0.55, -3.8)]
        self.p, self.l = rails(s, pts, 0.72, n, 0.5, steel(), wood("#8c5e39", "#573619"))
        for x, y, z, w_, h in ((-8, 4.5, -5, 2.2, 2.2), (8, 0, -3.8, 2.4, 2.1)):  # a tunnel mouth where the line comes in, and one where it leaves
            q, a = n.node(T(x, y, z) @ R("y", -90 * np.sign(x))), arch(w_, h)
            s.add(extrude(a, .03, .005), mat("#070606", 1.0, spec=0), T(0, 0, .02), q)
            s.add(extrude(a.buffer(.26).difference(a).difference(rect(-9, -9, 9, 0) if y == 0 else Polygon()), .3, .05), wood("#8a5a34", "#55341c"), T(0, 0, .12), q)
        posts = wood("#c08a55", "#855c33", axis=1)
        for x in np.arange(-7.4, 1.2, 1.35):  # trestle
            i = int(np.argmin(np.abs(self.p[:90, 0] - x)))
            y = self.p[i, 1]
            for z in (-5.5, -4.5):
                s.add(tube([(x, 0, z + (0.35 if z > -5 else -0.35)), (x, y - 0.1, z)], 0.09, 8), posts, parent=n)
            for yy in (y * 0.33, y * 0.66):
                s.add(tube([(x, yy, -5.75), (x, yy + 0.9, -4.25)], 0.055, 6), posts, parent=n)
        self.train = Train(s, 3, n)
        for i, c in enumerate(self.train.cars[1:]):
            for j in range(5):
                s.add(walnut(j), NUT, T(0.22 * math.sin(j * 2.1), 0.85 + 0.12 * (j % 2), -0.7 + 0.34 * j) @ R("x", 50 * j) @ S(0.62), c)
        g = np.random.default_rng(3)
        self.nuts = [(s.add(walnut(i % 5), NUT, parent=n), g.uniform(-1, 1, 3), g.uniform(0, 360, 3)) for i in range(16)]
        self.peg = Peg(s, T(6.2, 0, -6.4) @ R("y", -35), n, scale=0.95)
        w = L(3)
        self.board = n.node()
        s.add(box(10.3, 1.55, 0.16, 0.05), paint("#1d3f48", wear=0.45), T(-2.6, 8.02, -4.2), self.board)
        for x in (-6.6, 1.4):
            s.add(cyl(0.02, 2.0, 0, seg=6), cloth("#c9b485"), T(x, 8.7, -4.2), self.board)
        self.caps = [Caption(s, w[:4], (-2.6, 7.62, -4.0), 1.15, 9.4, "pop", leave=24.0, parent=n),
                     Caption(s, w[5:], (0.0, 0, -0.7), 1.75, 14.4, "flip", parent=n)]
        self.drop = Caption(s, w[4:5], (-3.4, 0, -2.6), 3.3, 8, "none", parent=n)
        s.panel((-5.5, 8.8, 2.4), (0, 3, -5), 7, 3.5, 2.8, "#ffe0ba", n)
        s.bulb((7.0, 8.2, -7.5), 1.0, "#ffb46b", 0.3, n, hidden=True)

    def play(self, s, b):
        L_ = self.l
        flat = float(np.interp(0.5, self.p[:, 0], L_))
        d = keys(b, (20.2, 4.2, lambda x: x), (22.75, flat, lambda x: x), (23.35, flat + 5.9, lambda x: into(x, 2)), (23.9, flat + 13.0, lambda x: out(x, 2)), (28.2, flat + 13.8, lambda x: out(x, 2)))
        self.train.ride(self.p, L_, d)
        t = b - 23.3
        for i, (it, v, r) in enumerate(self.nuts):
            it.show = t > 0
            if t > 0:
                q = t * 1.15
                y = 1.4 + (5.2 + 2.5 * v[1]) * q - 9.5 * q * q
                k = abs(math.sin(max(0, q - 0.75) * 7)) * 0.7 * math.exp(-3 * max(0, q - 0.75)) if y < 0.5 else 0
                hold = min(q, 0.95)
                it.m = T(3.2 + 5.0 * v[0] * hold, max(0.32, y) + (k if y < 0.5 else 0), -3.4 + 2.0 * v[2] * hold) @ R("x", r[0] + 500 * hold * v[1]) @ R("z", r[1] + 400 * hold * v[0]) @ S(0.62)
        tt = twos(b)
        self.board.m = T(0, 3.0 * into(ramp(b, 23.8, 24.2), 2), 0)
        node, x, hit, _, _ = self.drop.parts[0]
        node.show = 22.7 < tt < 24.35
        u = ramp(b, 22.75, 23.3)
        sq = 0.35 * math.exp(-6 * max(0, b - 23.3)) * math.cos(14 * max(0, b - 23.3)) if b > 23.3 else 0
        node.m = T(0, 7.4 * (1 - into(u, 2)), 0) @ S(1 + sq * .6, 1 - sq, 1) @ R("x", -95 * into(ramp(tt, 24.0, 24.35), 2))
        jump = 0.9 * abs(math.sin((tt - 23.3) * 5)) * math.exp(-2.5 * (tt - 23.3)) if tt > 23.3 else 0
        self.peg.pose(head=(-20 + 50 * ramp(tt, 23.2, 23.6), -22 + 30 * ramp(tt, 23.1, 23.5), 0), arms=((20 + 95 * ramp(tt, 23.2, 23.5), 40), (20 + 95 * ramp(tt, 23.2, 23.5), 40)), hop=jump, at=self.peg.place)
        for c in self.caps:
            c.frame(b)
        dip = smooth(ramp(b, 22.8, 23.5))
        shake = 0.16 * math.exp(-4 * max(0, b - 23.35)) * math.sin(b * 40) if b > 23.35 else 0
        return dict(pos=mix((-1.6, 6.1, 18.6), (0.5, 3.9, 19.4), dip) + (0, shake, 0), target=mix((-1.7, 5.35, -4), (0.55, 3.7, -4), dip) + (0, shake, 0), fov=25.5, focus=mix((0, 6, -4.7), (2, 1, -2.6), dip), aperture=0.12)


class Servant(Door):
    """Now I'm your servant and you're my boss: a weather house, where one figure's in only if the other's out."""
    n, span = 4, (28.15, 35.55)
    BOSS = .65  # his size. His doorway is as tall as he needs

    def set(self, s, n):
        Room(s, back=paint("#8fb7c9", wear=0.1, bump=0.03), floor=snow(), sides=paint("#7ea9bd", wear=0.2), parent=n)
        wall = wood("#b07a46", "#74481f", axis=0, rough=0.6)
        face = Polygon([(-6.3, 0), (6.3, 0), (6.3, 5.6), (0, 9.6), (-6.3, 5.6)]).difference(arch(3.9, 3.3, -3, -.01)).difference(arch(3.9, 5.0, 3, -.01))
        s.add(extrude(face, 0.5, 0.06), wall, T(0, 0.35, -4.6), n)
        for x, h in ((-3.0, 3.3), (3.0, 5.0)):
            a = arch(3.9, h, x)
            s.add(extrude(a.buffer(0.32).difference(a).difference(rect(-9, -2, 9, 0)), 0.3, 0.06), paint(CREAM, wear=0.5), T(0, 0.35, -4.25), n)
        for sx in (-1, 1):  # roof boards under snow
            s.add(box(8.6, 0.35, 5.4, 0.08), wood("#6d4526", "#432812", axis=2), T(sx * 3.45, 8.05, -5.2) @ R("z", -sx * 32.4), n)
            s.add(snowdrift(8.4, 0.75, 5.2, 4 + sx), snow(), T(sx * 3.55, 8.2, -5.2) @ R("z", -sx * 32.4), n)
        heart = blob([(0, -.75), (.72, .05), (.62, .62), (.22, .66), (0, .38), (-.22, .66), (-.62, .62), (-.72, .05)])
        s.add(extrude(heart, 0.2, 0.05), paint(RED, wear=0.5), T(0, 6.6, -4.3), n)
        s.add(box(13.2, 0.35, 4.2, 0.08), wall, T(0, 0.17, -3.4), n)
        # the turning beam
        self.beam = n.node(T(0, 0.38, -5.2))
        s.add(box(8.2, 0.14, 1.0, 0.05), wood("#8a5a30", "#53331a"), T(0, 0.05, 0), self.beam)
        s.add(cyl(0.35, 0.4, 0.05), brass(), parent=self.beam)
        for x in (-3.0, 3.0):
            s.add(cyl(1.35, 0.16, 0.05), paint("#2f6b52", wear=0.5), T(x, 0.06, 0), self.beam)
        self.peg = Peg(s, T(-3.0, 0.2, 0), self.beam, scale=0.98)
        s.add(extrude(blob([(-.42, .55), (.42, .55), (.62, -.6), (0, -.8), (-.62, -.6)]), 0.05, 0.02), cloth(CREAM), T(0, 1.15, 0.98) @ R("x", -10), self.peg.body)
        tray = self.peg.body.node(T(0, 1.62, 1.35))
        s.add(cyl(0.72, 0.07, 0.03), steel(rough=.15), parent=tray)
        for i, (x, z) in enumerate(((-.25, .1), (.25, .12), (0, -.24))):
            s.add(walnut(i), NUT, T(x, .3, z) @ R("x", 70 * i) @ S(0.48), tray)
        self.nut = Nutcracker(s, T(3.0, 0.2, -0.1), self.beam, self.BOSS, base=False)
        thr = self.beam.node(T(3.0, 0.2, -1.15) @ S(1.3))
        s.add(join(box(2.5, 3.9, 0.3, 0.12).at(T(0, 1.95, 0)), box(0.35, 1.5, 1.1, 0.1).at(T(-1.25, .75, .5)), box(0.35, 1.5, 1.1, 0.1).at(T(1.25, .75, .5))), paint("#5d1f33", wear=0.3), parent=thr)

        def crown(U, V):
            a, r = U * TAU, 1.0 + .10 * V
            return r * np.sin(a), V * (.40 + .42 * np.abs(((U * 8) % 1) * 2 - 1)), r * np.cos(a)
        self.crown = s.add(sheet(crown, 193, 6), foil(), parent=self.nut.hat)
        s.add(box(15.0, 1.62, 0.2, 0.06), paint("#1f4a4c", wear=0.5), T(0, 0.82, -1.08), n)
        s.add(snowdrift(14.6, 0.34, 0.5, 6), snow(), T(0, 1.6, -1.08), n)
        w = L(4)
        self.caps = [Caption(s, w[:4], (0.0, 0.0, -0.75), 1.75, 14.2, "flip", leave=32.45, parent=n),
                     Caption(s, w[4:], (0.0, 0.0, -0.75), 1.95, 14.2, "flip", parent=n)]
        g = np.random.default_rng(5)
        self.flakes = s.cloud(sphere(0.055, 8), snow(), np.repeat(np.eye(4)[None], 110, 0), n)
        self.f0 = g.uniform((-8, 0, -4), (8, 10, 0), (110, 3))
        s.panel((-6, 8.7, 3.0), (0, 3, -4), 6, 4, 3.0, "#ffe2bf", n)
        s.panel((7.5, 6, 2), (0, 3, -4), 3, 5, 1.0, "#a9c8ff", n)
        for x in (-3, 3):
            s.bulb((x, 4.6, -7.4), 1.0, "#ffb060", 0.3, n, hidden=True)

    def play(self, s, b):
        t = twos(b)
        # -1: you're out front. +1: it is.
        side = keys(t, (28.2, 0.3), (29.0, -1.0, lambda x: back(x, 1.4)), (32.6, -1.0), (33.5, 1.0, lambda x: back(x, 1.6)))
        self.beam.m = T(0, 0.38, -5.2) @ R("y", -21 * side)
        bow = smooth(ramp(t, 29.8, 30.4)) * (1 - 0.35 * ramp(t, 32.4, 33))
        self.peg.pose(head=(8, 18 * bow, 0), arms=((6, 62), (6, 62)), at=T(-3.0, 0.2, 0) @ R("x", 14 * bow))
        self.nut.pose(jaw=0.25 + 0.5 * abs(math.sin(t * 3.1)) * ramp(t, 33, 33.4), head=(-16 * ramp(t, 33.4, 34), 4, 0), arms=((14, 26), (14, 26)), spark=0.25 * ramp(t, 33.5, 34.2), at=self.nut.place)
        u = ramp(b, 33.6, 34.0)
        self.crown.m = T(0, 1.93 + 0.9 * (1 - u) ** 2, 0) @ S(max(.01, back(clamp(u * 1.6), 2)))
        self.crown.show = u > 0
        y = (self.f0[:, 1] - b * 1.1) % 10
        self.flakes.m = np.array([T(x + .25 * math.sin(b + i), yy, z) for i, ((x, _, z), yy) in enumerate(zip(self.f0, y))])
        for c in self.caps:
            c.frame(b)
        k = smooth(ramp(b, 32.4, 33.6))
        return dict(pos=mix((-1.5, 4.5, 19.6), (1.5, 4.5, 19.0), k), target=mix((-0.7, 3.95, -4), (0.7, 3.95, -4), k), fov=25.5, focus=(0, 2.6, -2.9), aperture=0.12)


SHOTS = [Sparks(), Circuits(), Loss(), Servant()]
