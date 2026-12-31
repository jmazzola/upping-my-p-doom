"""The front of the calendar: the opening, and the choruses, when the number goes up."""
from doors.a01_04 import Sparks
from film import *
from house import *
from props import *
from room import *
from shapes import *
from stage import *

GABLE = EAVES + 5 * 5.6


class Opening(Sparks):
    """The last normal Christmas. One push from the whole room into door 1."""
    name = "open"
    span = (-7.2, 3.5)
    whip_out = 0

    def build(self, s):
        super().build(s)
        self.home = living_room(s, self.house.node)
        self.board = Board(s, self.house.node, 1, " 5%", " 5%")
        for c in self.board.cap[:1]:
            c.root.show = False
        for x in (-34, 34):
            pulley(s, self.house.node, T(x, GABLE + 3.5, 4))
        s.add(box(96, 3.4, 7, .5), wood("#6b4526", "#3c2412"), T(0, GABLE + 7, 1), self.house.node)
        s.add(snowdrift(94, 5.5, 8, 3), snow(), T(0, GABLE + 8.4, 1), self.house.node)
        self.leak = s.bulb((0, 5.5, -1.2), 0, "#ffb45e", .5, hidden=True)

    def shutter_at(self, b):
        return 1 + 1.5 * ramp(b, -3.0, -1.8) * (1 - ramp(b, 2.4, 3.1))  # the little doors rush past: smear them, or they strobe

    def frame(self, s, b):
        super().frame(s, b)
        self.rays.show = self.leaf_angle(b) > 30  # they reach further than the closed door
        self.leak.power = 5 * smooth(ramp(b, -.2, 1.0)) * (1 - ramp(b, 1.4, 3.0))
        self.room[0].power = 10 * ramp(b, 2.6, 3.5)
        self.room[1].power = 4.2 * ramp(b, 2.6, 3.5)
        breathe(self.home, b)
        self.board.frame(b, EAVES + 9, GABLE + 3.5)
        for i, x in enumerate(self.home["bulbs"]):
            x.emit = .75 + .5 * math.sin(b * 2 + i * 1.7)
        # in door 1's space: from across the room to its front pose
        x, y, _, k, _ = PLACE[1]
        o = lambda p: (np.array(p, float) - (x, y, 0)) / k
        u = ramp(b, -4.2, 3.5)
        e = u * u * (3 - 2 * u)
        far, near = o((4, 104, 395)), np.array((0, 4.9, 20.5))
        z = far[2] * (near[2] / far[2]) ** (e ** 1.15)
        f = (z - near[2]) / (far[2] - near[2])
        drift = 1 - .05 * smooth(ramp(b, -7.2, 0.8))
        pos = near + (far - near) * f * drift
        tgt = np.array((0, 4.35, -3)) * (1 - f ** .8) + o((0, 97, 0)) * f ** .8
        return camera(pos, tgt, 25.5 + 8 * f, focus=float(np.linalg.norm(pos - tgt)), aperture=.16 + 1.2 * f)


def lit_box(s, house, n, color="#ffb765", power=9.0):
    """A lit compartment behind one of the calendar's doors."""
    f = house.node.node(spot_of(n))
    w = wood("#a9764a", "#6d4425", axis=2)
    s.add(shared("litbox", lambda: join(box(17, 10, .3, .02).at(T(0, 4.5, -9)), box(17, .3, 9, .02).at(T(0, -.15, -4.6)), box(17, .3, 9, .02).at(T(0, 9.15, -4.6)),
                                        box(.3, 9, 9, .02).at(T(-8.15, 4.5, -4.6)), box(.3, 9, 9, .02).at(T(8.15, 4.5, -4.6)))), w, parent=f)
    return s.bulb((0, 7.2, -3.4), power, color, .5, f)


class Hook(Shot):
    """I'm upping my P(doom): the sign goes up, and so does the number."""
    n, old, new = 1, " 5%", "20%"
    low, high = EAVES - 20, EAVES + 11
    fire = moon = lamps = 1.0
    beam = GABLE + 7.0
    upto = 24
    look = dict(ev=0.15)

    @property
    def name(self):
        return f"hook{self.n}"

    def slices_at(self, b):
        return 4 if self.board.doom - .15 < b < self.board.doom + .6 else 2

    def build(self, s):
        self.house = House(s, s.root, upto=self.upto)
        self.home = living_room(s, s.root, self.fire, self.moon, self.lamps, banner=False)
        self.board = Board(s, s.root, self.n, self.old, self.new)
        s.add(box(96, 3.4, 7, .5), wood("#6b4526", "#3c2412"), T(0, self.beam, 1), s.root)
        s.add(snowdrift(94, 5.5, 8, 3), snow(), T(0, self.beam + 1.4, 1), s.root)
        for x in (-34, 34):
            pulley(s, s.root, T(x, self.beam - 3.5, 4))
        self.key = s.panel((-110, 175, 120), (0, 100, 0), 60, 50, 230 * self.lamps, "#ffd3a0", s.root)
        self.rim = s.panel((120, 170, 60), (0, 105, 0), 40, 60, 190 * self.moon, "#8fb0ff", s.root)
        self.words = words("hook", self.n)
        self.at = [w["hit"] for w in self.words]
        g = np.random.default_rng(4)  # snow that gets shaken off the beam
        self.p0 = g.uniform((-50, 0, 4), (50, 3.5, 22), (320, 3))
        self.puff = s.cloud(sphere(.38, 8), snow(), np.repeat(np.eye(4)[None], 320, 0))
        self.extras(s)

    def extras(self, s):
        pass

    def fling(self, n, b, t):
        """Throw one of the calendar's doors open at beat t."""
        self.house.doors[n].m = T(-W / 2 + .08, .08, .3) @ R("y", -172 * back(ramp(b, t, t + .45), 1.1))

    def rise(self, b):
        """0..1, in heaves: one on up, one on -ping, one on my, locked by doom."""
        up = self.at[1]
        return keys(b, (up - .25, 0.0), (up + .2, .34, lambda x: back(x, 1.2)), (up + .3, .34), (up + .7, .68, lambda x: back(x, 1.2)), (up + .8, .68), (up + 1.3, .93, lambda x: back(x, 1.0)),
                    (self.at[3] - .1, .93), (self.board.doom, 1.0, lambda x: back(x, 2.6)))

    def play(self, s, b, y):
        pass

    def frame(self, s, b):
        y = self.low + (self.high - self.low) * self.rise(b)
        t = b - self.board.doom
        self.board.frame(b, y, self.beam - 3.5, sway=1.2 * math.exp(-3 * t) * math.sin(13 * t) if t > 0 else .5 * math.sin(b * 4), bright=self.bright(b))
        breathe(self.home, b, self.fire)
        for i, x in enumerate(self.home["bulbs"]):
            x.emit = max(.05, self.lamps) * (.75 + .5 * math.sin(b * 2 + i * 1.7))
        f = np.clip(t, 0, 9)
        i = np.arange(len(self.p0))
        m = np.zeros((len(i), 4, 4))
        k = (.6 + .4 * np.sin(i)) if t > 0 else 0 * i
        m[:, 0, 0] = m[:, 1, 1] = m[:, 2, 2] = k
        m[:, 3, 3] = 1
        m[:, 0, 3] = self.p0[:, 0] + 2 * np.sin(i * 1.3 + f * 3) * min(1, f)
        m[:, 1, 3] = self.beam - 1 + self.p0[:, 1] - 34 * (np.sqrt(f * f + .12) - .346) * (.7 + .3 * np.cos(i * 2.1))
        m[:, 2, 3] = self.p0[:, 2]
        self.puff.m = m
        self.play(s, b, y)
        hit = math.exp(-5 * t) * math.sin(30 * t) if t > 0 else 0.0
        return self.view(b, y, hit)

    def bright(self, b):
        return 1.0

    def view(self, b, y, hit):
        a, z = self.span
        u = smooth(ramp(b, a, self.board.doom))
        push = 1 - .10 * smooth(ramp(b, self.board.doom - .3, z))
        pos = np.array((mix(-34, 6, u), y + mix(-16, 4, u) + hit * .8, 156 * push))
        return camera(pos, (-4.5, y + 1.0 + hit * .5, 0), 26, roll=mix(-3.5, 0, u), focus=(0, y, 6), aperture=.9)


class Hook1(Hook):
    """5% to 20%. He does it himself, using his own weight and a basket of walnuts."""
    n, old, new, span = 1, " 5%", "20%", (48.55, 52.95)

    def extras(self, s):
        self.basket = s.node()
        s.add(lathe(fillet([(0, 0), (3.4, 0), (4.4, 4.6), (4.1, 4.6), (3.2, .5), (0, .5)], .2, 3), 40), wood("#b98a52", "#7a5228", axis=1, rough=.7, scale=1.4), parent=self.basket)
        for i in range(11):
            a = i * 2.4
            s.add(walnut(i % 5), NUT, T(2.2 * math.cos(a) * (i % 3) / 2, 4.6 + .5 * (i % 2), 2.2 * math.sin(a) * (i % 3) / 2) @ R("x", 40 * i) @ S(1.5), self.basket)
        self.peg = Peg(s, T(0, 4.4, 0), self.basket, scale=2.7)
        self.line = s.add(cyl(.35, 1, 0, seg=10), cloth("#c9b485"))
        for d in (1, 2, 3, 4, 5):
            lit_box(s, self.house, d)

    def play(self, s, b, y):
        t = twos(b)
        k = self.rise(b)
        yy = GABLE - 12 - 30 * k
        self.basket.m = T(-51, yy, 9) @ R("z", 4 * math.sin(b * 5)) @ S(1.25)
        self.line.m = T(-51, yy + 5, 9) @ S(1, GABLE + 4 - yy, 1)
        self.peg.pose(head=(28, 6 - 16 * k, 5 * math.sin(t * 4)), arms=((165, 0), (30 + 120 * ramp(t, 51.4, 51.9), 20)), at=self.peg.place)
        self.fling(2, b, 40), self.fling(4, b, 40)


def crank(s, m):
    """The winch on the side of the calendar. Returns the wheel."""
    n = s.node(m)
    s.add(box(30, 1.8, 20, .4), wood("#7a5030", "#452a16", scale=.6), T(9, -.9, 0), n)
    for x in (-3, 21):
        s.add(box(2, 17, 2, .3), wood("#6b4526", "#3c2412", axis=1, scale=.6), T(x, -8.5, -6) @ R("z", 0), n)
    s.add(box(4.5, 11, 4.5, .5), iron(), T(0, 5.5, -1), n)
    s.add(cyl(3.0, 6, .3), wood("#8a5c36", "#56361c", axis=1), T(0, 11, -8) @ R("x", 90), n)
    s.add(tube([(3.3 * math.cos(a), 11 + 3.3 * math.sin(a), -7.5 + 5 * a / 44) for a in np.linspace(0, 44, 260)], .42, 6), cloth("#c9b485"), parent=n)
    w = n.node(T(0, 11, 3))
    s.add(torus(6.0, .55, 64, 14).at(R("x", 90)), paint(RED, wear=.4), parent=w)
    for i in range(5):
        s.add(cyl(.42, 5.8, .1), brass(), R("z", 72 * i), w)
    s.add(cyl(1.3, 1.6, .2), brass(), T(0, 0, -.8) @ R("x", 90), w)
    s.add(cyl(.62, 4.2, .2), wood("#d9b98a", "#a07a4c", axis=1), T(0, 6.0, 0) @ R("x", 90), w)
    return w


class Hook2(Hook):
    """20% to 50%. Now the nutcracker has the crank, and the human is along for the ride."""
    n, old, new, span = 2, "20%", "50%", (128.65, 132.6)
    low = EAVES - 17
    wide = {9: 128.7, 13: 128.95, 2: 129.45, 18: 129.95, 4: 129.2, 20: 129.7, 15: 120}

    def extras(self, s):
        self.wheel = crank(s, T(54, EAVES - 14, 5))
        self.nut = Nutcracker(s, T(66, EAVES - 14, 4), scale=2.5)
        self.peg = Peg(s, scale=2.6)
        for d in self.wide:
            lit_box(s, self.house, d, "#dfe9ff" if d == 15 else "#ffb765", 26 if d == 15 else 9)

    def play(self, s, b, y):
        t = twos(b)
        _k, a = self.rise(b), 900 * self.rise(b)
        self.wheel.m = T(0, 11, 3) @ R("z", a)
        q = math.radians(900 * self.rise(t))
        sing = max([0] + [math.exp(-3.2 * (t - h)) for w in self.words for _, h in w["parts"] if t >= h - .05])
        self.nut.pose(jaw=.15 + .85 * sing, head=(-24, 4 - 8 * sing, 0), arms=((14, 78 + 24 * math.cos(q)), (18, 60 + 22 * math.cos(q))), spark=.12 + .3 * ramp(b, 131.8, 132.1), at=self.nut.place, lean=(6 * math.sin(q), 0), turn=-42)
        d = b - self.board.doom
        self.peg.pose(head=(8 + 10 * math.sin(t * 3), -12, 7 * math.sin(t * 6)), arms=((150 + 18 * math.sin(t * 9), 0), (150 - 18 * math.sin(t * 9), 0)),
                      at=T(-14, y + 16.6, 4.2) @ R("z", 6 * math.sin(t * 5)) @ S(2.6), hop=.9 * max(0, math.sin(d * 9)) * math.exp(-1.4 * d) if d > 0 else 0)
        for n, at in self.wide.items():
            self.fling(n, b, at)

    def view(self, b, y, hit):
        a, z = self.span
        u = smooth(ramp(b, a, self.board.doom))
        push = 1 - .08 * smooth(ramp(b, self.board.doom - .3, z))
        pos = np.array((mix(46, 14, u), y + mix(-20, 2, u) + hit * 1.1, 166 * push))
        return camera(pos, (mix(9, 11, u), y + mix(-1, 2.5, u) + hit * .8, 0), 28, roll=mix(4, 0, u), focus=(0, y, 6), aperture=.9)


class Hook3(Hook):
    """50% to 80%. The fire is out, nobody is at the crank, and it goes up anyway."""
    n, old, new, span = 3, "50%", "80%", (208.85, 212.35)
    fire, moon, lamps = .05, 2.3, .035
    upto, beam = 31, GABLE + 21.0
    look = dict(ev=0.55, gain=(.94, 1.0, 1.08))

    def extras(self, s):
        self.wheel = crank(s, T(54, EAVES - 14, 5))
        self.peg = Peg(s, T(-39, .9, 112), scale=2.7)
        g = np.random.default_rng(8)
        for i in range(16):  # what came down with him
            x, z = g.uniform(-14, 14), g.uniform(-10, 14)
            s.add(box(g.uniform(2, 7), .3, g.uniform(1.5, 5), .05), paper("#a97c4a"), T(-37 + x, 1.1 + .2 * i / 16, 108 + z) @ R("y", g.uniform(0, 180)) @ R("x", g.uniform(-9, 9)))
        self.back = s.panel((20, 70, 40), (-39, 6, 112), 30, 30, 26, "#a9c1ff", s.root)

    def play(self, s, b, y):
        t = twos(b)
        self.wheel.m = T(0, 11, 3) @ R("z", 700 * self.rise(b))
        up = smooth(ramp(t, 208.9, 210.2))
        d = b - self.board.doom
        self.peg.pose(head=(-6, -34 * up, 4 * (1 - up)), arms=((12, 10), (12, 10)), lean=0, at=self.peg.place @ R("y", 192) @ R("x", 12 * (1 - up) + (4 * math.exp(-4 * d) if d > 0 else 0)))

    def bright(self, b):
        return .55 + .6 * math.exp(-1.2 * (b - self.board.doom)) * (b > self.board.doom) + .25 * (b > self.board.doom)

    def view(self, b, y, hit):
        u = smooth(ramp(b, *self.span))
        return camera((mix(-31, -26, u), 6.5 + hit * .25, mix(166, 158, u)), (-3, mix(56, 63, u) + hit * .3, 0), 44, focus=(0, y, 6), aperture=.5)


SHOTS = [Opening(), Hook1(), Hook2(), Hook3()]
