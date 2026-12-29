within Lib;
package Nested
    import Lib.Constants;

    partial model Base
        parameter Real k = 2;
        replaceable model Component = Lib.Nested.First;
        Component component;
    end Base;
end Nested;
