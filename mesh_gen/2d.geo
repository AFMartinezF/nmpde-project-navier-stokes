// =====================================================
// 2D rectangular domain with cylindrical through-hole
// Dimensions: 220 x 41
// Cylinder center: (20, 20)
// Cylinder radius: 5
// =====================================================

// Mesh sizes (default values, overridable from command line)
If (!Exists(lc_coarse))
    lc_coarse = 2.0;
EndIf

If (!Exists(lc_fine))
    lc_fine = 0.2;
EndIf

Point(1)  = {0, 0, 0, lc_coarse};
Point(10) = {0, 20, 0, lc_coarse};
Point(4)  = {0, 41, 0, lc_coarse};

Point(2)  = {220, 0, 0, lc_coarse};
Point(11) = {220, 20, 0, lc_coarse};
Point(3)  = {220, 41, 0, lc_coarse};

Line(1) = {1, 2};
Line(2) = {2, 11};
Line(5) = {11, 3};
Line(3) = {3, 4};
Line(4) = {4, 10};
Line(6) = {10, 1};

// Circle center (20, 20), radius 5
Point(5) = {20, 20, 0, lc_fine};
Point(6) = {20, 15, 0, lc_fine};
Point(7) = {25, 20, 0, lc_fine};
Point(8) = {20, 25, 0, lc_fine};
Point(9) = {15, 20, 0, lc_fine};

Circle(14) = {6, 5, 7};
Circle(15) = {7, 5, 8};
Circle(16) = {8, 5, 9};
Circle(17) = {9, 5, 6};

// Middle line segments at y = 20 (left and right of the circle)
Line(12) = {10, 9};
Line(13) = {7, 11};

// Outer loop and circular hole loop
Curve Loop(18) = {1, 2, 5, 3, 4, 6};
Curve Loop(19) = {14, 15, 16, 17};
Plane Surface(20) = {18, 19};

// Embed the middle line segments so mesh edges align along y = 20
Curve{12, 13} In Surface{20};